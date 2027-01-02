//! Exact resolvents for unordered pairs, triples and sign choices.

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::factorization::factor_univariate_polynomial_with_primes;
use symrs_algebra::finite_field::{FiniteFieldPolynomial, PrimeField};
use symrs_algebra::{
    FactorizationError, FactorizationLimits, FactorizationOutcome, PrimePool, Symbol,
    UniPolynomial, factor_univariate_polynomial_with_limits,
};

use super::super::finite::field_error;
use crate::{AntError, Result};

pub(super) struct PairResolvent {
    factor_degrees: u128,
    pub(super) matching: Option<UniPolynomial>,
}

impl PairResolvent {
    pub(super) fn factor(integral: &[BigInt], inert_prime: Option<u64>) -> Result<Self> {
        let n = integral.len() - 1;
        let coefficients = pair_sums(integral)?;
        let pool = lifting_prime(&coefficients, inert_prime)?;
        let resolvent = UniPolynomial::from_coefficients(
            coefficients.into_iter().map(BigRational::from_integer),
        );
        let factors = factor_resolvent(&resolvent, pool)?;

        let mut factor_degrees = 1_u128;
        let mut matching = None;
        for (f, multiplicity) in factors {
            let d = f.coefficients().len() - 1;
            for _ in 0..multiplicity {
                factor_degrees |= factor_degrees << d;
            }
            // A simple degree-n/2 factor picks out n/2 distinct pairs. Root
            // transitivity makes every vertex have valence one. Repeated
            // values do not identify individual pairs and cannot be used.
            if 2 * d == n && multiplicity == 1 {
                matching = Some(f);
            }
        }
        Ok(Self {
            factor_degrees,
            matching,
        })
    }

    pub(super) fn permits_blocks(&self, n: usize, size: usize) -> bool {
        // All pairs internal to blocks form a G-invariant multiset, hence
        // a rational factor of this degree, even if some sums coincide.
        let inner_pairs = n * (size - 1) / 2;
        self.factor_degrees & (1 << inner_pairs) != 0
    }
}

// Write h(y) = y³ + ay² + by − c with roots u², v², w². The four values
// uv + vw + wu (signs modulo simultaneous negation) are distinct: flipping
// u changes the sum by 2u(v+w) ≠ 0, and likewise for v or w. The three
// ways to pair the four choices correspond to flipping u, v or w. Since
// h is irreducible, the image on the choices contains a 3-cycle; hence the
// quartic has orbit sizes 4 or 1+3.
pub(super) fn transitive_sign_choices(squares: &UniPolynomial) -> Result<bool> {
    let a = squares.coefficient(2);
    let b = squares.coefficient(1);
    let c = -squares.coefficient(0);
    let quartic = UniPolynomial::from_coefficients([
        b.pow(2) + a * &c * BigInt::from(4),
        -c * BigInt::from(8),
        -b * BigInt::from(2),
        BigRational::zero(),
        BigRational::one(),
    ]);
    Ok(factor_resolvent(&quartic, None)?.len() == 1)
}

pub(super) fn factor_resolvent(
    polynomial: &UniPolynomial,
    pool: Option<PrimePool>,
) -> Result<Vec<(UniPolynomial, u32)>> {
    symrs_core::check_cancelled()?;
    let variable = Symbol::new("t");
    let degree = polynomial.coefficients().len() - 1;
    let limits = FactorizationLimits::unbounded().with_max_degree(degree);
    let resolvent = polynomial.to_polynomial(&variable);
    let result = match pool {
        Some(primes) => factor_univariate_polynomial_with_primes(&resolvent, limits, &primes),
        None => factor_univariate_polynomial_with_limits(&resolvent, limits),
    };
    match result {
        // PolynomialFactorization::factors guarantees ascending degree; the
        // sextic and septic orbit tables use this order.
        Ok(FactorizationOutcome::Complete(factors)) => factors
            .factors()
            .iter()
            .map(|factor| {
                let f = UniPolynomial::from_polynomial(factor.polynomial(), &variable, degree)
                    .map_err(|_| AntError::Arithmetic("invalid Galois resolvent factor"))?;
                Ok((f, factor.multiplicity()))
            })
            .collect(),
        Ok(FactorizationOutcome::ResourceExhausted(_)) => {
            Err(AntError::ResourceLimit("Galois resolvent factorization"))
        }
        Err(FactorizationError::Cancelled(reason)) => Err(AntError::Cancelled(reason)),
        _ => Err(AntError::Arithmetic(
            "Galois resolvent factorization failed",
        )),
    }
}

// An n-cycle has just floor(n/2) orbits on pairs, so its prime avoids
// exponential recombination at a split prime. Keep the standard factorizer
// when distinct sums coalesce modulo this otherwise good prime.
fn lifting_prime(coefficients: &[BigInt], inert_prime: Option<u64>) -> Result<Option<PrimePool>> {
    let Some(prime) = inert_prime else {
        return Ok(None);
    };
    let field = PrimeField::new(prime).map_err(field_error)?;
    let reduced = FiniteFieldPolynomial::from_integer_coefficients(field, coefficients)
        .map_err(field_error)?;
    if reduced
        .gcd(&reduced.derivative())
        .map_err(field_error)?
        .degree()
        != Some(0)
    {
        return Ok(None);
    }
    Ok(PrimePool::new(&[prime]))
}

// Newton sums for roots of the integral monic model a^(n-1) f(t/a),
// where a = lc(f). Scaling every root by a preserves the permutation action.
pub(super) fn root_powers(integral: &[BigInt], count: usize) -> Vec<BigInt> {
    let n = integral.len() - 1;
    let mut scale = BigInt::one();
    let mut coefficients = integral[..n].to_vec();
    for coefficient in coefficients.iter_mut().rev() {
        *coefficient *= &scale;
        scale *= &integral[n];
    }
    let mut powers = Vec::with_capacity(count + 1);
    powers.push(BigInt::from(n));
    for k in 1..=count {
        let mut sum = BigInt::zero();
        for j in 1..=n.min(k - 1) {
            sum -= &coefficients[n - j] * &powers[k - j];
        }
        if k <= n {
            sum -= &coefficients[n - k] * k;
        }
        powers.push(sum);
    }
    powers
}

pub(super) fn pair_sums(integral: &[BigInt]) -> Result<Vec<BigInt>> {
    let n = integral.len() - 1;
    let degree = n * (n - 1) / 2;
    let powers = root_powers(integral, degree);
    let pairs: Vec<_> = (1..=degree).map(|k| pair_moment(&powers, k)).collect();
    from_moments(&pairs)
}

fn pair_moment(powers: &[BigInt], k: usize) -> BigInt {
    // Sum (x_i + x_j)^k over ordered pairs, remove the diagonal,
    // then divide by two to count each unordered pair exactly once.
    let mut sum = -(&powers[k] << k);
    let mut binomial = BigInt::one();
    for j in 0..=k {
        sum += &binomial * &powers[j] * &powers[k - j];
        binomial = binomial * (k - j) / (j + 1);
    }
    sum / 2
}

pub(super) fn septic_triple_orbits(integral: &[BigInt]) -> Result<Vec<usize>> {
    const DEGREE: usize = 35; // binomial(7, 3)
    let powers = root_powers(integral, DEGREE);
    let mut pairs = Vec::with_capacity(DEGREE + 1);
    let mut triples = Vec::with_capacity(DEGREE);
    let mut three_pow = BigInt::one();
    for k in 0..=DEGREE {
        symrs_core::check_cancelled()?;
        pairs.push(pair_moment(&powers, k));
        if k == 0 {
            continue;
        }
        // Add a third root to each pair. The collisions are 2x_i+x_j
        // for i != j; subtract all i,j and restore the diagonal 3x_i.
        // Every unordered triple occurs once per choice of the third root.
        three_pow *= 3;
        let mut sum = &powers[k] * &three_pow;
        let mut binomial = BigInt::one();
        for j in 0..=k {
            sum += &binomial * (&pairs[j] - (&powers[j] << j)) * &powers[k - j];
            binomial = binomial * (k - j) / (j + 1);
        }
        triples.push(sum / 3);
    }
    let resolvent = UniPolynomial::from_coefficients(
        from_moments(&triples)?
            .into_iter()
            .map(BigRational::from_integer),
    );
    factor_resolvent(&resolvent, None)?
        .into_iter()
        .map(|(f, multiplicity)| {
            // A 7-cycle acts irreducibly on the rational sum-zero subspace
            // (cyclotomic polynomial Φ₇). A collision between two triples would
            // therefore force all differences of roots to vanish.
            if multiplicity != 1 {
                return Err(AntError::Arithmetic("repeated septic triple sums"));
            }
            Ok(f.coefficients().len() - 1)
        })
        .collect()
}

// Invert the Newton identities to recover the monic resolvent.
pub(super) fn from_moments(moments: &[BigInt]) -> Result<Vec<BigInt>> {
    let mut coefficients = Vec::with_capacity(moments.len() + 1);
    coefficients.push(BigInt::one());
    for k in 1..=moments.len() {
        let numerator: BigInt = coefficients
            .iter()
            .zip(moments[..k].iter().rev())
            .map(|(coefficient, power)| coefficient * power)
            .sum();
        let (coefficient, remainder) = (-numerator).div_rem(&BigInt::from(k));
        if !remainder.is_zero() {
            return Err(AntError::Arithmetic("nonintegral Galois resolvent"));
        }
        coefficients.push(coefficient);
    }
    coefficients.reverse();
    Ok(coefficients)
}
