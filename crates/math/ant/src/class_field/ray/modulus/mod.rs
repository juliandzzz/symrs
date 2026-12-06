use std::collections::{BTreeMap, HashSet};

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::ball::RealBall;
use symrs_algebra::extension::{AlgebraicRoot, ExtensionError};
use symrs_algebra::high_precision::{BinaryPrecision, MAX_BINARY_PRECISION_BITS};
use symrs_algebra::ntheory::factor_int;

use super::limits::RayClassLimits;
use crate::number_field::units::unit_group_with_limits;
use crate::number_field::{FractionalIdeal, IntegralIdeal, NumberField, NumberFieldElement};
use crate::{AntError, Result};

/// A nonzero finite ideal and a set of real places of its field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RayClassModulus {
    finite: IntegralIdeal,
    real_places: Vec<usize>,
}

impl RayClassModulus {
    /// Constructs a modulus. Real places are zero-based, in increasing order
    /// of the real roots of the field’s defining polynomial; the input may
    /// list them in any order, without duplicates.
    pub fn new(finite: IntegralIdeal, mut real_places: Vec<usize>) -> Result<Self> {
        if finite.norm().is_zero() {
            return Err(AntError::InvalidInput(
                "a ray modulus has nonzero finite ideal",
            ));
        }
        real_places.sort_unstable();
        if real_places
            .last()
            .is_some_and(|&index| index >= finite.field().signature().0)
            || real_places.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(AntError::InvalidInput("invalid real places of ray modulus"));
        }
        Ok(Self {
            finite,
            real_places,
        })
    }

    /// The finite ideal of the modulus.
    #[must_use]
    pub fn finite_ideal(&self) -> &IntegralIdeal {
        &self.finite
    }

    /// The selected real places, in increasing order.
    #[must_use]
    pub fn real_places(&self) -> &[usize] {
        &self.real_places
    }
}

#[derive(Debug)]
pub(super) struct LocalRay {
    conductor: RayClassModulus,
    signs: RealSigns,
    quotient: LocalQuotient,
}

impl LocalRay {
    pub(super) fn compute(modulus: &RayClassModulus, limits: RayClassLimits) -> Result<Self> {
        let primes = finite_prime_support(&modulus.finite, limits.max_modulus_norm)?;
        let order = local_order(modulus, &primes)?;
        let signs = RealSigns::new(modulus, limits.max_sign_digits)?;
        let mut conductor = modulus.clone();
        let quotient = if order.is_one() {
            conductor.finite = modulus.finite.field().unit_ideal();
            LocalQuotient::trivial()
        } else {
            let units = unit_group_with_limits(modulus.finite.field(), limits.units)?;
            let generators = std::iter::once(units.torsion_generator())
                .chain(units.fundamental_units())
                .collect::<Vec<_>>();
            let mut quotient = LocalQuotient::compute(
                modulus,
                &signs,
                &generators,
                order,
                limits.max_unit_images,
            )?;
            let index = quotient.index.clone();
            let mut try_shrink = |candidate: RayClassModulus| -> Result<_> {
                let order = local_order(&candidate, &primes)?;
                let smaller = LocalQuotient::compute(
                    &candidate,
                    &signs,
                    &generators,
                    order,
                    limits.max_unit_images,
                )?;
                if smaller.index == index {
                    quotient = smaller;
                    Ok(Some(candidate))
                } else {
                    Ok(None)
                }
            };
            // The maps to smaller moduli are surjective with the same ordinary
            // class group. Equality of local indices is equivalent to equality
            // of the ray class fields. A modulus defines the same field iff it
            // is divisible by the conductor, so each place can be minimized once.
            for prime in &primes {
                let mut candidate = conductor.clone();
                let complement = prime.complement()?;
                while prime.contains_ideal(&candidate.finite)? {
                    let quotient = FractionalIdeal::new(
                        candidate.finite.mul(&complement)?,
                        prime.norm().clone(),
                    )?;
                    assert!(quotient.denominator().is_one());
                    candidate.finite = quotient.numerator().clone();
                    let Some(smaller) = try_shrink(candidate.clone())? else {
                        break;
                    };
                    conductor = smaller;
                }
            }
            let mut i = 0;
            while i < conductor.real_places.len() {
                let mut candidate = conductor.clone();
                candidate.real_places.remove(i);
                if let Some(smaller) = try_shrink(candidate)? {
                    conductor = smaller;
                } else {
                    i += 1;
                }
            }
            quotient
        };
        Ok(Self {
            conductor,
            signs,
            quotient,
        })
    }

    pub(super) fn conductor(&self) -> &RayClassModulus {
        &self.conductor
    }

    pub(super) fn index(&self) -> &BigInt {
        &self.quotient.index
    }

    pub(super) fn in_artin_domain(&self, ideal: &IntegralIdeal) -> Result<bool> {
        let finite = self.conductor.finite_ideal();
        Ok(ideal.field() == finite.field()
            && !ideal.norm().is_zero()
            && ideal.add(finite)?.norm().is_one())
    }

    pub(super) fn admits_generator_prime(&self, prime: u64) -> bool {
        !self
            .conductor
            .finite
            .norm()
            .is_multiple_of(&BigInt::from(prime))
    }

    pub(super) fn principal_is_trivial(
        &self,
        numerator: &NumberFieldElement,
        denominator: &BigInt,
    ) -> Result<bool> {
        let Some(units) = &self.quotient.units else {
            return Ok(true);
        };
        Ok(units.contains(&LocalValue::new(
            &self.conductor,
            &self.signs,
            numerator,
            denominator,
        )?))
    }
}

#[derive(Debug)]
struct LocalQuotient {
    index: BigInt,
    units: Option<HashSet<LocalValue>>,
}

impl LocalQuotient {
    fn trivial() -> Self {
        Self {
            index: BigInt::one(),
            units: None,
        }
    }

    fn compute(
        modulus: &RayClassModulus,
        signs: &RealSigns,
        generators: &[&NumberFieldElement],
        order: BigInt,
        max_images: usize,
    ) -> Result<Self> {
        if order.is_one() {
            return Ok(Self::trivial());
        }
        let units = unit_image(modulus, signs, generators, max_images)?;
        let (index, remainder) = order.div_rem(&BigInt::from(units.len()));
        assert!(remainder.is_zero());
        Ok(Self {
            units: (!index.is_one()).then_some(units),
            index,
        })
    }
}

#[derive(Debug, Clone, Eq, Hash, PartialEq)]
struct LocalValue {
    residue: Vec<BigInt>,
    negatives: Vec<bool>,
}

impl LocalValue {
    fn new(
        modulus: &RayClassModulus,
        signs: &RealSigns,
        numerator: &NumberFieldElement,
        denominator: &BigInt,
    ) -> Result<Self> {
        let ideal = &modulus.finite;
        debug_assert!(denominator > &BigInt::zero());
        let residue = if ideal.norm().is_one() {
            Vec::new()
        } else {
            let mut coordinates = ideal.field().integral_coordinates(numerator)?;
            if !denominator.is_one() {
                // N(m₀) annihilates O/m₀, and our representative denominators
                // are coprime to this integer, not just to m₀ as ideals.
                let gcd = denominator.extended_gcd(ideal.norm());
                assert!(gcd.gcd.is_one());
                for coordinate in &mut coordinates {
                    *coordinate *= &gcd.x;
                }
            }
            reduce(ideal, coordinates)
        };
        let negatives = signs.negative_pattern(numerator, &modulus.real_places)?;
        Ok(Self { residue, negatives })
    }

    fn mul(&self, rhs: &Self, finite: &IntegralIdeal) -> Result<Self> {
        let field = finite.field();
        let residue = if finite.norm().is_one() {
            Vec::new()
        } else {
            let a = field.integral_element(&self.residue)?;
            let b = field.integral_element(&rhs.residue)?;
            reduce(finite, field.integral_coordinates(&a.mul(&b)?)?)
        };
        let negatives = self
            .negatives
            .iter()
            .zip(&rhs.negatives)
            .map(|(a, b)| a ^ b)
            .collect();
        Ok(Self { residue, negatives })
    }
}

fn finite_prime_support(finite: &IntegralIdeal, max_norm: u64) -> Result<Vec<IntegralIdeal>> {
    let norm = finite
        .norm()
        .to_u64()
        .filter(|&norm| norm <= max_norm)
        .ok_or(AntError::ResourceLimit("finite ray modulus norm"))?;
    let mut support = Vec::new();
    for prime in factor_int(&BigUint::from(norm)).into_keys() {
        let p = prime.to_u64().expect("factor of word-sized modulus norm");
        for factor in finite.field().prime_decomposition(p)? {
            if factor.ideal().contains_ideal(finite)? {
                support.push(factor.ideal().clone());
            }
        }
    }
    Ok(support)
}

fn local_order(modulus: &RayClassModulus, primes: &[IntegralIdeal]) -> Result<BigInt> {
    let mut order = modulus.finite.norm().clone() << modulus.real_places.len();
    for prime in primes {
        if prime.contains_ideal(&modulus.finite)? {
            let (remaining, remainder) = order.div_rem(prime.norm());
            assert!(remainder.is_zero());
            order = remaining * (prime.norm() - 1_u32);
        }
    }
    Ok(order)
}

fn unit_image(
    modulus: &RayClassModulus,
    signs: &RealSigns,
    generators: &[&NumberFieldElement],
    limit: usize,
) -> Result<HashSet<LocalValue>> {
    if limit == 0 {
        return Err(AntError::ResourceLimit("ray unit image size"));
    }
    let one = BigInt::one();
    let identity = LocalValue::new(modulus, signs, &modulus.finite.field().one(), &one)?;
    let generators = generators
        .iter()
        .map(|g| LocalValue::new(modulus, signs, g, &one))
        .collect::<Result<Vec<_>>>()?;
    let mut orbit = vec![identity.clone()];
    let mut images = HashSet::from([identity]);
    let mut i = 0;
    while i < orbit.len() {
        for g in &generators {
            let value = orbit[i].mul(g, &modulus.finite)?;
            if images.insert(value.clone()) {
                if orbit.len() == limit {
                    return Err(AntError::ResourceLimit("ray unit image size"));
                }
                orbit.push(value);
            }
        }
        i += 1;
    }
    Ok(images)
}

fn reduce(ideal: &IntegralIdeal, mut coordinates: Vec<BigInt>) -> Vec<BigInt> {
    for (i, row) in ideal.hnf_basis().iter().enumerate() {
        let quotient = coordinates[i].div_floor(&row[i]);
        for (coordinate, entry) in coordinates[i..].iter_mut().zip(&row[i..]) {
            *coordinate -= &quotient * entry;
        }
    }
    coordinates
}

#[derive(Debug)]
struct RealSigns {
    roots: BTreeMap<usize, AlgebraicRoot>,
    max_digits: u32,
}

impl RealSigns {
    fn new(modulus: &RayClassModulus, max_digits: u32) -> Result<Self> {
        let field: &NumberField = modulus.finite.field();
        let roots = modulus
            .real_places
            .iter()
            .map(|&i| {
                let poly = field
                    .polynomial()
                    .iter()
                    .cloned()
                    .map(BigRational::from_integer);
                let root = AlgebraicRoot::new(poly, i).map_err(|error| match error {
                    ExtensionError::ResourceLimit => {
                        AntError::ResourceLimit("real ray place isolation")
                    }
                    _ => AntError::Arithmetic("failed to isolate a real ray place"),
                })?;
                Ok((i, root))
            })
            .collect::<Result<_>>()?;
        let max_digits = max_digits.min((MAX_BINARY_PRECISION_BITS - 32) / 4);
        Ok(Self { roots, max_digits })
    }

    fn negative_pattern(
        &self,
        element: &NumberFieldElement,
        places: &[usize],
    ) -> Result<Vec<bool>> {
        let (constant, tail) = element
            .coefficients()
            .split_first()
            .expect("positive degree field");
        if tail.iter().all(Zero::is_zero) {
            return Ok(vec![constant < &BigRational::zero(); places.len()]);
        }
        places
            .iter()
            .map(|i| self.is_negative(self.roots[i].clone(), element))
            .collect()
    }

    fn is_negative(&self, mut root: AlgebraicRoot, element: &NumberFieldElement) -> Result<bool> {
        let mut digits = self.max_digits.min(8);
        loop {
            let precision = BinaryPrecision::new(4 * digits + 32)?;
            let (lo, hi) = root.refine(digits);
            let x = RealBall::from_bounds(lo.clone(), hi.clone(), precision)
                .expect("ordered real root bounds");
            let value = element
                .coefficients()
                .iter()
                .rev()
                .fold(RealBall::zero(precision), |v, c| {
                    v.mul(&x).add(&RealBall::from_rational(c, precision))
                });
            if value.is_strictly_positive() {
                return Ok(false);
            }
            if value.is_strictly_negative() {
                return Ok(true);
            }
            if digits == self.max_digits {
                return Err(AntError::ResourceLimit("real ray place sign refinement"));
            }
            digits = (2 * digits).min(self.max_digits);
        }
    }
}
