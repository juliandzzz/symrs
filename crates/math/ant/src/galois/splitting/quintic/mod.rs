//! Certify an affine labeling of five roots, without choosing a complex embedding.
//! The six orderings modulo AGL(1,5) replace a symbolic sextic resolvent.

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::finite_field::{FiniteFieldError, FiniteFieldPolynomial, PrimeField};
use symrs_algebra::ntheory::sieve_primes;

use crate::galois::finite::{field_error, squarefree_factor_degrees};
use crate::padic::{PadicField, PadicLimits};
use crate::{AntError, Result};

use super::{
    AlgExtElem, AlgebraicExtension, Automorphism, Expr, ExtPoly, Generator, SplittingField,
    SplittingLimits, UniPolynomial, algebra_error, check_coefficient_bits,
};

/// The roots are x[i]/scale. Every Galois permutation acts on i by i ↦ a + bi.
pub(in crate::galois) struct AffineRoots {
    pub(in crate::galois) x: [BigInt; 5],
    pub(in crate::galois) scale: BigInt,
    pub(in crate::galois) modulus: BigInt,
}

impl AffineRoots {
    /// `coefficients` omits the leading one of a monic quintic.
    pub(in crate::galois) fn certify(coefficients: [&BigRational; 5]) -> Result<Option<Self>> {
        Self::lift(coefficients, |h| 36 * h + 96)
    }

    fn lift(
        coefficients: [&BigRational; 5],
        precision: impl FnOnce(u64) -> u64,
    ) -> Result<Option<Self>> {
        // Clear the denominators of a_i s^(5-i), not those of a_i s:
        // f(mx) should usually need s=m rather than m^5.
        let mut scale = BigInt::one();
        for (i, coefficient) in coefficients.iter().enumerate().rev() {
            let k = 5 - i as u32;
            let denominator = coefficient.denom();
            let missing = denominator / denominator.gcd(&scale.pow(k));
            let root = missing.nth_root(k);
            scale *= if root.pow(k) == missing {
                root
            } else {
                missing
            };
        }
        let mut integral = std::array::from_fn::<_, 6, _>(|_| BigInt::one());
        let mut height = 1u64;
        for (i, a) in coefficients.iter().enumerate() {
            integral[i] = a.numer() * (scale.pow(5 - i as u32) / a.denom());
            // For |x| >= B = 2^height the lower terms sum to less than |x|^5.
            height = height.max(1 + integral[i].bits().div_ceil(5 - i as u64));
        }
        if integral[0].is_zero() {
            return Ok(None);
        }
        // The moment norm needs (20 B^6)^6. For radicals, |y_i| ≤ 1885 B^4
        // so the largest weighted sum is ≤ 8(5·1885 B^4)^5 (2B)^15.
        let bits = u32::try_from(precision(height))
            .map_err(|_| AntError::ResourceLimit("quintic lift precision"))?;
        let Some((roots, modulus)) = split_lift(&integral, bits)? else {
            return Ok(None);
        };
        let bound = BigInt::from(10) << (6 * height);
        // An affine change of coordinates sends any ordered pair to (0,1).
        for [a, b, c] in [
            [2, 3, 4],
            [2, 4, 3],
            [3, 2, 4],
            [3, 4, 2],
            [4, 2, 3],
            [4, 3, 2],
        ] {
            let order = [0, 1, a, b, c];
            let x = order.map(|i| roots[i].clone());
            if affine_moments(&x, &modulus, &bound) {
                return Ok(Some(Self { x, modulus, scale }));
            }
        }
        Ok(None)
    }

    pub(in crate::galois) fn integer(&self, residue: BigInt) -> BigInt {
        centered(residue, &self.modulus)
    }

    /// D and E are products along the sides and diagonals of the pentagon.
    /// Doubling the indices sends (D,E) to (E,-D); (DE)^2 is the discriminant.
    pub(in crate::galois) fn differences(&self) -> [BigInt; 2] {
        [1, 2].map(|step| {
            (0..5).fold(BigInt::one(), |d, i| {
                d * (&self.x[i] - &self.x[(i + step) % 5]) % &self.modulus
            })
        })
    }
}

fn split_lift(integral: &[BigInt], bits: u32) -> Result<Option<([BigInt; 5], BigInt)>> {
    for p in sieve_primes(4096) {
        if p <= 12 || (&integral[0] % p).is_zero() {
            continue;
        }
        let field = PrimeField::new(p).map_err(field_error)?;
        let polynomial = FiniteFieldPolynomial::from_integer_coefficients(field, integral)
            .map_err(field_error)?;
        let Some(degrees) = squarefree_factor_degrees(polynomial.clone())? else {
            continue;
        };
        match degrees.as_slice() {
            [1, 1, 1, 1, 1] => {}
            [5] | [1, 4] | [1, 2, 2] => continue,
            _ => return Ok(None), // no element of AGL(1,5) has this cycle type
        }
        let factors = match polynomial.factor_squarefree_monic() {
            Ok(Some(factors)) => factors,
            Ok(None) | Err(FiniteFieldError::FactorizationSplitLimit { .. }) => continue,
            Err(e) => return Err(field_error(e)),
        };
        let digits = bits.div_ceil(p.ilog2());
        let padic = PadicField::with_limits(p, PadicLimits::default().with_max_digits(digits))?;
        let mut roots = [const { BigInt::ZERO }; 5];
        for (root, factor) in roots.iter_mut().zip(factors) {
            let seed = BigInt::from(field.negate(factor.coefficients()[0]));
            let lift = padic.hensel_lift_root(integral, &seed, digits)?;
            *root = lift
                .unit_residue()
                .expect("nonzero seeds are units")
                .clone();
        }
        return Ok(Some((roots, BigInt::from(p).pow(digits))));
    }
    Err(AntError::ResourceLimit("quintic completely split prime"))
}

fn affine_moments(x: &[BigInt; 5], modulus: &BigInt, bound: &BigInt) -> bool {
    // Each moment sum x_i^k (x_{i-1}x_{i+1} + x_{i-2}x_{i+2}) is an algebraic
    // integer with at most six conjugates (affine stabilizer) bounded by 10 B^6.
    // If its centered residue is also this small then the norm of the difference
    // is divisible by the modulus but strictly smaller: equality is exact.
    let mut terms: [_; 5] = std::array::from_fn(|i| {
        (&x[(i + 4) % 5] * &x[(i + 1) % 5] + &x[(i + 3) % 5] * &x[(i + 2) % 5]) % modulus
    });
    // Moment zero is symmetric. Vandermonde inversion recovers every pairing
    // equivariantly; distinct roots distinguish the three possible pairings.
    // Preserving all opposite pairs means preserving midpoints, hence affinity.
    (1..=4).all(|_| {
        for (term, root) in terms.iter_mut().zip(x) {
            *term = (&*term * root) % modulus;
        }
        centered(terms.iter().sum(), modulus).abs() <= *bound
    })
}

fn centered(residue: BigInt, modulus: &BigInt) -> BigInt {
    let n = residue.mod_floor(modulus);
    if (&n << 1) > *modulus { n - modulus } else { n }
}

/// The caller has already certified irreducibility over Q. A transitive affine
/// subgroup with odd permutations has order 20.
pub(super) fn frobenius_field(
    factor: &ExtPoly,
    limits: SplittingLimits,
) -> Result<Option<SplittingField>> {
    let coefficients: [_; 5] =
        std::array::from_fn(|i| factor.coefficient(i).as_rational().expect("over Q"));
    // θ = x₀ + 2x₁ separates all ordered pairs: a rational relation between
    // roots with coefficient sum zero would give a kernel in the irreducible
    // augmentation representation of the transitive 5-cycle over Q.
    // In the Lagrange numerators below there are 171 differences, 19 linear
    // factors and one root, times DE. Thus their height is bounded by
    // 20(6B)^171(4B)^19 B (2B)^10, the denominator by (6B)^190 (2B)^10.
    let Some(lifted) = AffineRoots::lift(coefficients.each_ref(), |h| 201 * h + 512)? else {
        return Ok(None);
    };
    let [d, e] = lifted.differences();
    let sign = (d * e) % &lifted.modulus;
    let disc = lifted.integer(&sign * &sign);
    if !disc.is_negative() && disc.sqrt().pow(2) == disc {
        return Ok(None);
    }
    if limits.max_field_degree < 20 {
        return Err(AntError::ResourceLimit("splitting-field degree"));
    }
    if limits.max_primitive_scales < 2 {
        return Err(AntError::ResourceLimit("primitive-element scales"));
    }
    let nodes: Vec<BigInt> = affine_permutations()
        .map(|p| &lifted.x[p[0]] + &lifted.x[p[1]] * 2u8)
        .collect();
    let minimal = node_polynomial(&nodes, &lifted.modulus);
    let coefficients = minimal.iter().enumerate().map(|(i, n)| {
        BigRational::new(lifted.integer(n.clone()), lifted.scale.pow((20 - i) as u32))
    });
    let minimal_q = UniPolynomial::from_coefficients(coefficients);
    check_coefficient_bits(minimal_q.coefficient_bits(), limits)?;
    let field = AlgebraicExtension::new(
        minimal_q.coefficients().iter().cloned(),
        Expr::symbol("_splitting_generator"),
    )
    .map_err(algebra_error)?;
    let roots = interpolate(&lifted, &sign, &nodes, &minimal, &field, limits)?;
    Ok(Some(SplittingField {
        field,
        roots,
        generator: Generator::AffinePair,
    }))
}

pub(super) fn automorphisms(roots: &[(AlgExtElem, u32)]) -> Result<Vec<Automorphism>> {
    affine_permutations()
        .map(|p| {
            let beta = &roots[p[1]].0;
            let image = beta
                .add(beta)
                .and_then(|twice| roots[p[0]].0.add(&twice))
                .map_err(algebra_error)?;
            Ok(Automorphism {
                image,
                permutation: p.into(),
            })
        })
        .collect()
}

fn affine_permutations() -> impl Iterator<Item = [usize; 5]> {
    // The images of 0 and 1 determine the permutation in lexicographic order.
    (0..5).flat_map(|a| {
        (0..5).filter_map(move |next| {
            let b = (5 + next - a) % 5;
            (b != 0).then(|| std::array::from_fn(|i| (a + b * i) % 5))
        })
    })
}

fn node_polynomial(nodes: &[BigInt], modulus: &BigInt) -> Vec<BigInt> {
    let mut polynomial = vec![BigInt::one()];
    for node in nodes {
        polynomial.push(BigInt::ZERO);
        for i in (1..polynomial.len()).rev() {
            polynomial[i] = (&polynomial[i - 1] - node * &polynomial[i]) % modulus;
        }
        polynomial[0] = (-node * &polynomial[0]) % modulus;
    }
    polynomial
}

fn interpolate(
    lifted: &AffineRoots,
    sign: &BigInt,
    nodes: &[BigInt],
    minimal: &[BigInt],
    field: &AlgebraicExtension,
    limits: SplittingLimits,
) -> Result<Vec<(AlgExtElem, u32)>> {
    // The sign on ordered pairs equals the sign on five letters. Multiplying
    // the Vandermonde and its Lagrange numerators by DE makes both invariant,
    // hence ordinary integers. This works even when nodes collide modulo p.
    let modulus = &lifted.modulus;
    let (determinant, minors) = vandermonde_minors(nodes, sign, modulus);
    let denominator = lifted.integer(determinant) * &lifted.scale;
    if denominator.is_zero() {
        return Err(AntError::Arithmetic("nonseparating quintic generator"));
    }
    let mut coordinates = std::array::from_fn::<_, 5, _>(|_| vec![BigInt::ZERO; 20]);
    for (i, ((node, minor), permutation)) in nodes
        .iter()
        .zip(minors)
        .zip(affine_permutations())
        .enumerate()
    {
        let weight = if i % 2 == 0 { minor } else { -minor };
        let values = permutation.map(|j| &weight * &lifted.x[j] % modulus);
        let mut quotient = BigInt::one();
        for j in (0..20).rev() {
            for (row, value) in coordinates.iter_mut().zip(&values) {
                row[j] += value * &quotient;
            }
            quotient = (node * quotient + &minimal[j]) % modulus;
        }
    }
    coordinates
        .into_iter()
        .map(|row| {
            let coefficients = row
                .into_iter()
                .enumerate()
                .map(|(j, value)| {
                    let coefficient = BigRational::new(
                        lifted.integer(value) * lifted.scale.pow(j as u32),
                        denominator.clone(),
                    );
                    check_coefficient_bits(
                        coefficient.numer().bits().max(coefficient.denom().bits()),
                        limits,
                    )?;
                    Ok(coefficient)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((field.from_coefficients(coefficients), 1))
        })
        .collect()
}

/// Accumulate all Vandermonde minors in quadratic time. When appending a node,
/// the minor omitting i gains all the new differences except the i-th.
fn vandermonde_minors(nodes: &[BigInt], sign: &BigInt, modulus: &BigInt) -> (BigInt, Vec<BigInt>) {
    let mut determinant = sign.clone();
    let mut minors: Vec<BigInt> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let mut prefix = BigInt::one();
        for (minor, earlier) in minors.iter_mut().zip(nodes) {
            *minor = (&*minor * &prefix) % modulus;
            prefix = prefix * (earlier - node) % modulus;
        }
        let mut suffix = BigInt::one();
        for (minor, earlier) in minors.iter_mut().zip(nodes).rev() {
            *minor = (&*minor * &suffix) % modulus;
            suffix = suffix * (earlier - node) % modulus;
        }
        minors.push(determinant.clone());
        determinant = determinant * prefix % modulus;
    }
    (determinant, minors)
}
