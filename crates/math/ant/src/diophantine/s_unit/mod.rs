use std::collections::BTreeSet;

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::ntheory::is_prime;

use crate::number_field::ReducedLattice;
use crate::{AntError, Result};

/// Work bounds for the certified rational S-unit solver.
#[derive(Clone, Copy, Debug)]
pub struct SUnitLimits {
    max_primes: usize,
    max_padic_digits: u32,
    max_candidates: usize,
}

impl Default for SUnitLimits {
    fn default() -> Self {
        Self {
            max_primes: 5,
            max_padic_digits: 512,
            max_candidates: 2_000_000,
        }
    }
}

impl SUnitLimits {
    /// Caps the number of primes in the input support.
    #[must_use]
    pub const fn with_max_primes(mut self, count: usize) -> Self {
        self.max_primes = count;
        self
    }

    /// Caps the precision of the modular logarithms.
    #[must_use]
    pub const fn with_max_padic_digits(mut self, digits: u32) -> Self {
        self.max_padic_digits = digits;
        self
    }

    /// Caps the number of candidate pairs tested after lattice reduction.
    #[must_use]
    pub const fn with_max_candidates(mut self, candidates: usize) -> Self {
        self.max_candidates = candidates;
        self
    }
}

/// Finds every ordered pair of rational S-units with sum 1.
pub fn solve_s_unit(primes: &[u64]) -> Result<Vec<(BigRational, BigRational)>> {
    solve_s_unit_with_limits(primes, SUnitLimits::default())
}

/// Applies Yu’s valuation bound, reduces it with exact p-adic lattices and
/// enumerates primitive positive triples A + B = C. An exhausted bound returns
/// an error, never a partial list.
pub fn solve_s_unit_with_limits(
    primes: &[u64],
    limits: SUnitLimits,
) -> Result<Vec<(BigRational, BigRational)>> {
    let mut support = primes.to_vec();
    support.sort_unstable();
    support.dedup();
    if support.len() > limits.max_primes {
        return Err(AntError::ResourceLimit("S-unit prime count"));
    }
    for &prime in &support {
        if !is_prime(&BigUint::from(prime)) {
            return Err(AntError::NotPrime(prime));
        }
    }
    let bound = if support.len() < 2 {
        1
    } else {
        reduce_bound(&support, limits.max_padic_digits)?
    };
    let mut search = Search {
        support: &support,
        bound,
        remaining: limits.max_candidates,
        solutions: BTreeSet::new(),
    };
    search.enumerate(&support, &BigInt::one(), &BigInt::one())?;
    Ok(search.solutions.into_iter().collect())
}

fn reduce_bound(primes: &[u64], max_digits: u32) -> Result<u32> {
    let mut bound = initial_bound(primes)?;
    loop {
        let mut next = 1;
        for &p in primes {
            next = next.max(prime_exponent_bound(primes, p, &bound, max_digits)?);
        }
        if BigInt::from(next) >= bound {
            return bound
                .to_u32()
                .ok_or(AntError::ResourceLimit("S-unit exponent bound"));
        }
        bound = BigInt::from(next);
    }
}

fn initial_bound(primes: &[u64]) -> Result<BigInt> {
    // Alvarado et al., arXiv:1903.00977, Theorem 3.1 and §§3.2–3.3. Apply Yu to
    // (U/V)^2, with U and V the two positive terms not divisible by p.
    // In Q(i) for odd p or Q(ζ₃) for p=2, e_p=1, f_p≤2, d=2 and Yu’s
    // auxiliary condition holds. The other rational primes are independent.
    // Use c(1)≤1473, a(1)≤32, k₃≤p²4^(n+2), k₄≤8(n+1)p, and h(q)≤q.
    // Thus B_max < C₀ log(2 B_max) for B_max≥2; (2 C₀)² is larger.
    let n = u32::try_from(primes.len() - 1).map_err(|_| AntError::ResourceLimit("S-unit rank"))?;
    let exponent = n
        .checked_mul(2)
        .and_then(|v| v.checked_add(3))
        .ok_or(AntError::ResourceLimit("S-unit rank"))?;
    let p = BigInt::from(*primes.last().expect("at least two primes"));
    let heights: BigInt = primes.iter().copied().map(BigInt::from).product();
    let constant = BigInt::from(377_088)
        * BigInt::from(n + 1).pow(exponent)
        * p.pow(3)
        * BigInt::from(4).pow(n + 2)
        * heights;
    Ok((constant * 2_u32).pow(2))
}

fn prime_exponent_bound(primes: &[u64], p: u64, bound: &BigInt, max_digits: u32) -> Result<u32> {
    let n = primes.len() - 1;
    let radius = BigRational::from_integer(bound.pow(2) * n);
    let digits_estimate = (bound.bits() * (n as u64 + 1)).div_ceil(u64::from(p.ilog2()));
    let digits_start = u32::try_from(digits_estimate).unwrap_or(u32::MAX).max(3);
    let prime = BigInt::from(p);
    for digits in digits_start.min(max_digits)..=max_digits {
        if digits <= 2 {
            continue;
        }
        let modulus = prime.pow(digits);
        let base_depth = if p == 2 { 2 } else { 1 };
        let logarithms: Vec<_> = primes
            .iter()
            .copied()
            .filter(|&q| q != p)
            .map(|q| unit_log(q, &prime, &modulus, digits, base_depth))
            .collect();
        let log_modulus = prime.pow(digits - base_depth);
        let lattice = congruence_basis(&logarithms, &prime, log_modulus);
        if ReducedLattice::new(lattice).nonzero_norm_squared_lower() > &radius {
            return Ok(digits - 1);
        }
        // Do not require improvement over a previously certified integer cutoff.
        if let Some(b) = bound.to_u32().filter(|&b| b <= digits) {
            return Ok(b);
        }
    }
    Err(AntError::ResourceLimit("S-unit p-adic lattice precision"))
}

fn unit_log(q: u64, p: &BigInt, modulus: &BigInt, digits: u32, depth: u32) -> BigInt {
    // (Z/p^e)^× principal units have generator 1+p (odd p) or 5 (p=2).
    // Lift its discrete logarithm one base-p digit at a time; the last
    // nonzero digit of (1+p^depth)^(p^j)-1 is exactly 1 by the binomial theorem.
    let torsion_power = if depth == 2 {
        BigInt::from(2)
    } else {
        p - 1_u32
    };
    let mut residual = BigInt::from(q).modpow(&torsion_power, modulus);
    let mut place = BigInt::one();
    let mut digit_scale = p.pow(depth);
    let mut inverse_power = (BigInt::one() + &digit_scale)
        .modinv(modulus)
        .expect("principal unit");
    let mut answer = BigInt::zero();
    for _ in depth..digits {
        let digit = ((&residual - 1_u32) / &digit_scale).mod_floor(p);
        answer += &digit * &place;
        residual = (residual * inverse_power.modpow(&digit, modulus)) % modulus;
        inverse_power = inverse_power.modpow(p, modulus);
        place *= p;
        digit_scale *= p;
    }
    answer
}

fn congruence_basis(logarithms: &[BigInt], p: &BigInt, mut modulus: BigInt) -> Vec<Vec<BigInt>> {
    let n = logarithms.len();
    let divisor = logarithms.iter().fold(modulus.clone(), |g, x| g.gcd(x));
    modulus /= &divisor;
    let mut rows: Vec<_> = (0..n)
        .map(|i| (0..n).map(|j| BigInt::from(i == j)).collect::<Vec<_>>())
        .collect();
    if modulus.is_one() {
        return rows;
    }
    let coefficients: Vec<_> = logarithms.iter().map(|x| x / &divisor).collect();
    let pivot = coefficients
        .iter()
        .position(|x| !(x % p).is_zero())
        .expect("removed common p-part");
    let inverse = coefficients[pivot].modinv(&modulus).expect("unit pivot");
    for (i, row) in rows.iter_mut().enumerate() {
        row[pivot] = if i == pivot {
            modulus.clone()
        } else {
            (-&coefficients[i] * &inverse).mod_floor(&modulus)
        };
    }
    rows
}

struct Search<'a> {
    support: &'a [u64],
    bound: u32,
    remaining: usize,
    solutions: BTreeSet<(BigRational, BigRational)>,
}

impl Search<'_> {
    fn enumerate(&mut self, rest: &[u64], a: &BigInt, b: &BigInt) -> Result<()> {
        let Some((&p, tail)) = rest.split_first() else {
            return self.check(a, b);
        };
        self.enumerate(tail, a, b)?;
        let mut power = BigInt::one();
        for _ in 0..self.bound {
            power *= p;
            self.enumerate(tail, &(a * &power), b)?;
            self.enumerate(tail, a, &(b * &power))?;
        }
        Ok(())
    }

    fn check(&mut self, a: &BigInt, b: &BigInt) -> Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(AntError::ResourceLimit("S-unit candidate pairs"))?;
        if a > b {
            return Ok(());
        }
        let c = a + b;
        let mut rest = c.clone();
        for &p in self.support {
            let p = BigInt::from(p);
            while (&rest % &p).is_zero() {
                rest /= &p;
            }
        }
        if rest.is_one() {
            for (p, q, d) in [
                (a.clone(), b.clone(), &c),
                (-a, c.clone(), b),
                (-b, c.clone(), a),
            ] {
                let u = BigRational::new(p, d.clone());
                let v = BigRational::new(q, d.clone());
                self.solutions.insert((u.clone(), v.clone()));
                self.solutions.insert((v, u));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn s_unit_two_and_three() {
        let solutions = solve_s_unit(&[3, 2, 3]).unwrap();
        assert_eq!(solutions.len(), 21);
        assert!(solutions.contains(&(
            BigRational::new(1.into(), 9.into()),
            BigRational::new(8.into(), 9.into())
        )));
        assert!(solutions.contains(&(
            BigRational::new((-1).into(), 8.into()),
            BigRational::new(9.into(), 8.into())
        )));
    }

    #[test]
    fn s_unit_three_prime_support() {
        let solutions = solve_s_unit(&[2, 3, 5]).unwrap();
        assert_eq!(solutions.len(), 99);
        assert!(solutions.iter().all(|(u, v)| (u + v).is_one()));
    }

    #[test]
    fn s_unit_trivial_support_and_budget() {
        assert!(solve_s_unit(&[]).unwrap().is_empty());
        assert!(solve_s_unit(&[3]).unwrap().is_empty());
        assert_eq!(solve_s_unit(&[2]).unwrap().len(), 3);
        assert_eq!(solve_s_unit(&[4]), Err(AntError::NotPrime(4)));
        assert!(matches!(
            solve_s_unit_with_limits(&[2, 3], SUnitLimits::default().with_max_candidates(0)),
            Err(AntError::ResourceLimit(_))
        ));
    }
}
