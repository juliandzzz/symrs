//! Certified p-adic exponent bounds and a modular sieve for rational S-units.

use std::collections::BTreeSet;

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::linear::lattice::{ExactReductionError, LllRows};
use symrs_algebra::ntheory::is_prime;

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
        Self::unbounded()
    }
}

impl SUnitLimits {
    /// No caller-imposed limits on the support, p-adic precision or sieve.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_primes: usize::MAX,
            max_padic_digits: u32::MAX,
            max_candidates: usize::MAX,
        }
    }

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
    symrs_core::check_cancelled()?;
    let mut support = Vec::new();
    support
        .try_reserve_exact(primes.len())
        .map_err(|_| AntError::ResourceLimit("S-unit prime storage"))?;
    support.extend_from_slice(primes);
    support.sort_unstable();
    support.dedup();
    if support.len() > limits.max_primes {
        return Err(AntError::ResourceLimit("S-unit prime count"));
    }
    for &prime in &support {
        symrs_core::check_cancelled()?;
        if !is_prime(&BigUint::from(prime)) {
            return Err(AntError::NotPrime(prime));
        }
    }
    // Exactly one term in a primitive positive triple is even.
    if support.first() != Some(&2) {
        return Ok(Vec::new());
    }
    let bounds = if support.len() == 1 {
        vec![1]
    } else {
        reduce_bounds(&support, limits.max_padic_digits)?
    };
    let mut search = Search {
        support: &support,
        remaining: limits.max_candidates,
        triples: BTreeSet::new(),
    };
    search.enumerate(bounds)?;
    search.into_solutions()
}

fn reduce_bounds(primes: &[u64], max_digits: u32) -> Result<Vec<u32>> {
    let mut bound = initial_bound(primes)?;
    let mut bounds = vec![u32::MAX; primes.len()];
    loop {
        let mut next = 1;
        for (&p, cutoff) in primes.iter().zip(&mut bounds) {
            symrs_core::check_cancelled()?;
            *cutoff = (*cutoff).min(prime_exponent_bound(primes, p, &bound, max_digits)?);
            next = next.max(*cutoff);
        }
        if BigInt::from(next) >= bound {
            return Ok(bounds);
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
    // Thus B_max < C₀ log(2 B_max) for B_max≥2.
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
    // With h = bits(C₀) ≥ 4, log(4h C₀) < log₂(4h C₀) < 2h.
    // Since x/log(2x) increases for x ≥ 2, B_max < 2h C₀.
    let bits = constant.bits();
    Ok(constant * bits * 2_u32)
}

fn prime_exponent_bound(primes: &[u64], p: u64, bound: &BigInt, max_digits: u32) -> Result<u32> {
    let n = primes.len() - 1;
    let radius = BigRational::from_integer(bound.pow(2) * n);
    let bits = bound
        .bits()
        .checked_mul(primes.len() as u64)
        .ok_or(AntError::ResourceLimit("S-unit lattice size"))?;
    let estimate = bits.div_ceil(u64::from(p.ilog2()));
    let start = u32::try_from(estimate)
        .unwrap_or(u32::MAX)
        .min(max_digits)
        .max(3);
    let prime = BigInt::from(p);
    let depth = if p == 2 { 2 } else { 1 };
    for digits in start..=max_digits {
        symrs_core::check_cancelled()?;
        let modulus = prime.pow(digits - depth);
        let logarithms = unit_logs(primes, p, &modulus)?;
        if excludes_short_vector(&logarithms, p, digits - depth, &radius)? {
            return Ok(digits - 1);
        }
        if let Some(b) = bound.to_u32().filter(|&b| b <= digits) {
            return Ok(b);
        }
    }
    Err(AntError::ResourceLimit("S-unit p-adic lattice precision"))
}

// For M = p^(digits-depth), let D = M p^depth. Raise the principal
// unit q^t ≡ 1 mod p^depth to M, so q^(tM) ≡ 1 mod D. The map
// q ↦ (q^(tM) - 1)/D mod M is additive on products (M divides D),
// and kills units congruent to ±1 mod D by the binomial theorem.
fn unit_logs(primes: &[u64], p: u64, modulus: &BigInt) -> Result<Vec<BigInt>> {
    let (torsion, base) = if p == 2 { (2, 4) } else { (p - 1, p) };
    let exponent = modulus * torsion;
    let scale = modulus * base;
    let precision = &scale * modulus;
    primes
        .iter()
        .filter(|&&q| q != p)
        .map(|&q| {
            symrs_core::check_cancelled()?;
            let power = BigInt::from(q).modpow(&exponent, &precision);
            Ok((power - 1_u32) / &scale)
        })
        .collect()
}

// Lift the congruence kernel one machine word at a time. Reducing the
// intermediate bases avoids a single pivot hundreds of bits longer than
// every other coordinate. No approximate norm enters the final test.
fn excludes_short_vector(
    logs: &[BigInt],
    p: u64,
    mut digits: u32,
    radius: &BigRational,
) -> Result<bool> {
    let n = logs.len();
    let storage = AntError::ResourceLimit("S-unit lattice storage");
    let cells = n.checked_mul(n).ok_or(storage.clone())?;
    std::alloc::Layout::array::<BigInt>(cells).map_err(|_| storage.clone())?;
    let mut basis = Vec::new();
    basis.try_reserve_exact(n).map_err(|_| storage.clone())?;
    for i in 0..n {
        symrs_core::check_cancelled()?;
        let mut row = Vec::new();
        row.try_reserve_exact(n).map_err(|_| storage.clone())?;
        row.resize(n, BigInt::zero());
        row[i] = BigInt::one();
        basis.push(row);
    }
    let delta = BigRational::new(3.into(), 4.into());
    let mut lifted = BigInt::one();
    while digits != 0 {
        let step = digits.min(u64::MAX.ilog(p));
        let modulus = BigInt::from(p.pow(step));
        let residues = basis
            .iter()
            .map(|row| {
                let dot: BigInt = row.iter().zip(logs).map(|(x, y)| x * y).sum();
                (dot / &lifted).mod_floor(&modulus)
            })
            .collect::<Vec<_>>();
        restrict_basis(&mut basis, &residues, p, &modulus);
        let (gso, _) = LllRows::basis_only(&mut basis)
            .reduce_4tier(&delta)
            .map_err(|err| match err {
                ExactReductionError::Cancelled(reason) => AntError::Cancelled(reason),
                ExactReductionError::InvalidRow(_) => {
                    AntError::Arithmetic("invalid S-unit lattice")
                }
            })?;
        // The last nonzero GS coordinate of a lattice vector is integral.
        // Later kernels are sublattices, so an early exclusion remains valid.
        if gso.squared_norms().iter().all(|length| length > radius) {
            return Ok(true);
        }
        lifted *= modulus;
        digits -= step;
    }
    Ok(false)
}

fn restrict_basis(rows: &mut [Vec<BigInt>], residues: &[BigInt], p: u64, modulus: &BigInt) {
    let divisor = residues.iter().fold(modulus.clone(), |g, x| g.gcd(x));
    if divisor == *modulus {
        return;
    }
    let modulus = modulus / &divisor;
    let coefficients: Vec<_> = residues.iter().map(|x| x / &divisor).collect();
    let pivot = coefficients
        .iter()
        .position(|x| !(x % p).is_zero())
        .expect("removed common p-part");
    let inverse = coefficients[pivot].modinv(&modulus).expect("unit pivot");
    let direction = rows[pivot].clone();
    for (i, row) in rows.iter_mut().enumerate() {
        if i == pivot {
            for entry in row {
                *entry *= &modulus;
            }
        } else {
            let multiplier = (&coefficients[i] * &inverse).mod_floor(&modulus);
            for (entry, x) in row.iter_mut().zip(&direction) {
                *entry -= x * &multiplier;
            }
        }
    }
}

struct Search<'a> {
    support: &'a [u64],
    remaining: usize,
    triples: BTreeSet<(BigInt, BigInt)>,
}

impl Search<'_> {
    fn enumerate(&mut self, mut bounds: Vec<u32>) -> Result<()> {
        while bounds[0] != 0 {
            symrs_core::check_cancelled()?;
            // Peel the largest prime-power range. Before lowering the bound
            // on p to k-1, recover every triple whose p-term is 0 mod p^k.
            let (pivot, &p) = self
                .support
                .iter()
                .enumerate()
                .max_by_key(|&(i, &p)| BigUint::from(p).pow(bounds[i]))
                .expect("nonempty even support");
            // A smaller k weakens the sieve but covers the entire top range.
            let k = (bounds[pivot] / 2 + 1).min(u64::MAX.ilog(p));
            let modulus = p.pow(k);
            let [left, right] = ExponentBox::split(self.support, &bounds, p)?;
            self.sieve(&left, &right, modulus)?;
            bounds[pivot] = k - 1;
        }
        Ok(())
    }

    // All other primes occur in the two remaining terms x,y with signed
    // exponents in [-b,b] (zero includes primes on the omitted term).
    // Match x/y ≡ ±1 by comparing the left ratio with the inverse right
    // ratio up to sign. This avoids scanning their Cartesian product.
    fn sieve(&mut self, left: &ExponentBox, right: &ExponentBox, modulus: u64) -> Result<()> {
        let mut table = Vec::new();
        table
            .try_reserve_exact(left.count)
            .map_err(|_| AntError::ResourceLimit("S-unit residue table storage"))?;
        for entry in left.residues(modulus) {
            symrs_core::check_cancelled()?;
            table.push(entry);
        }
        table.sort_unstable_by_key(|&(key, _)| key);
        for (key, j) in right.residues(modulus) {
            symrs_core::check_cancelled()?;
            let start = table.partition_point(|&(r, _)| r < key);
            for &(_, i) in table[start..].iter().take_while(|&&(r, _)| r == key) {
                symrs_core::check_cancelled()?;
                let (mut x, mut y) = (BigInt::one(), BigInt::one());
                left.expand(i, &mut x, &mut y);
                right.expand(j, &mut y, &mut x);
                // The reciprocal has the same key. The only equal pair
                // (1,1) belongs to the final layer modulo two.
                if x < y || (x == y && modulus == 2) {
                    self.check(x, y)?;
                }
            }
        }
        Ok(())
    }

    fn check(&mut self, x: BigInt, y: BigInt) -> Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(AntError::ResourceLimit("S-unit candidate pairs"))?;
        // The omitted term can be the sum or a summand.
        if self.is_supported(&x + &y) {
            self.triples.insert((x.clone(), y.clone()));
        }
        if x != y {
            let difference = y - &x;
            if self.is_supported(difference.clone()) {
                self.triples.insert(if x < difference {
                    (x, difference)
                } else {
                    (difference, x)
                });
            }
        }
        Ok(())
    }

    fn is_supported(&self, mut value: BigInt) -> bool {
        for &p in self.support {
            while (&value % p).is_zero() {
                value /= p;
            }
        }
        value.is_one()
    }

    fn into_solutions(self) -> Result<Vec<(BigRational, BigRational)>> {
        let mut solutions = Vec::new();
        let capacity = self
            .triples
            .len()
            .checked_mul(6)
            .ok_or(AntError::ResourceLimit("S-unit solution count"))?;
        solutions
            .try_reserve_exact(capacity)
            .map_err(|_| AntError::ResourceLimit("S-unit solution storage"))?;
        for (a, b) in self.triples {
            symrs_core::check_cancelled()?;
            let c = &a + &b;
            for (p, q, d) in [
                (a.clone(), b.clone(), &c),
                (-&a, c.clone(), &b),
                (-&b, c.clone(), &a),
            ] {
                // Disjoint prime supports make every fraction primitive.
                let u = BigRational::new_raw(p, d.clone());
                let v = BigRational::new_raw(q, d.clone());
                solutions.push((u.clone(), v.clone()));
                solutions.push((v, u));
            }
        }
        solutions.sort_unstable();
        solutions.dedup();
        Ok(solutions)
    }
}

// A box of signed exponents indexed by a mixed-radix integer.
struct ExponentBox {
    factors: Vec<(u64, usize)>, // (prime, radix = 2*bound + 1)
    count: usize,
}

impl ExponentBox {
    fn split(primes: &[u64], bounds: &[u32], pivot: u64) -> Result<[Self; 2]> {
        let mut factors: Vec<_> = primes
            .iter()
            .copied()
            .zip(bounds.iter().copied())
            .filter(|&(p, b)| p != pivot && b != 0)
            .collect();
        factors.sort_unstable_by_key(|&(_, b)| std::cmp::Reverse(b));
        let mut halves = [const {
            Self {
                factors: Vec::new(),
                count: 1,
            }
        }; 2];
        for (p, b) in factors {
            let side = usize::from(halves[0].count > halves[1].count);
            let half = &mut halves[side];
            let width = (b as usize)
                .checked_mul(2)
                .and_then(|v| v.checked_add(1))
                .ok_or(AntError::ResourceLimit("S-unit exponent radix"))?;
            half.count = half
                .count
                .checked_mul(width)
                .ok_or(AntError::ResourceLimit("S-unit residue index"))?;
            half.factors.push((p, width));
        }
        halves.sort_unstable_by_key(|half| half.count);
        Ok(halves)
    }

    // A digit advances from -b to b by multiplying by p. On a carry,
    // reset it to -b by multiplying by p^(-2b). Stream the larger box.
    fn residues(&self, modulus: u64) -> impl Iterator<Item = (u64, usize)> {
        let mul =
            move |a: u64, b: u64| ((u128::from(a) * u128::from(b)) % u128::from(modulus)) as u64;
        let m = BigUint::from(modulus);
        let mut residue = 1;
        let mut steps = Vec::with_capacity(self.factors.len());
        for &(p, width) in &self.factors {
            let start = BigUint::from(p)
                .modinv(&m)
                .expect("distinct support primes")
                .modpow(&BigUint::from(width / 2), &m)
                .to_u64()
                .expect("word-sized residue");
            residue = mul(residue, start);
            steps.push((p, width, mul(start, start)));
        }
        (0..self.count).map(move |index| {
            let key = residue.min(modulus - residue);
            let mut next = index + 1;
            for &(p, width, reset) in &steps {
                if !next.is_multiple_of(width) {
                    residue = mul(residue, p);
                    break;
                }
                residue = mul(residue, reset);
                next /= width;
            }
            (key, index)
        })
    }

    // Only the matching indices need arbitrary-precision expansion.
    fn expand(&self, mut index: usize, x: &mut BigInt, y: &mut BigInt) {
        for &(p, width) in &self.factors {
            let digit = index % width;
            index /= width;
            let center = width / 2;
            if digit != center {
                let exponent = u32::try_from(digit.abs_diff(center)).expect("bounded exponent");
                let term = if digit > center { &mut *x } else { &mut *y };
                *term *= BigInt::from(p).pow(exponent);
            }
        }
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
    fn four_and_five_prime_supports() {
        for (support, count) in [(&[2, 3, 5, 7][..], 375), (&[2, 3, 5, 7, 11][..], 1137)] {
            let solutions = solve_s_unit(support).unwrap();
            assert_eq!(solutions.len(), count);
            assert!(solutions.iter().all(|(u, v)| (u + v).is_one()));
            assert!(solutions.contains(&(
                BigRational::new(7.into(), 25.into()),
                BigRational::new(18.into(), 25.into()),
            )));
        }
    }

    #[test]
    fn six_prime_support() {
        check_support(&[2, 3, 5, 7, 11, 13], 3267, 1_771_561);
    }

    #[test]
    fn sparse_and_reordered_supports() {
        check_support(&[23, 17, 5, 3, 2], 507, 17_408);
        check_support(&[17, 5, 13, 3, 2, 11, 3], 2037, 3_341_637);
    }

    #[test]
    fn seven_prime_support() {
        check_support(&[2, 3, 5, 7, 11, 13, 17], 8595, 27_295_744);
    }

    // Counts and largest heights cross-checked by enumerating smooth
    // integers through 2^30 and testing sums of disjoint-support pairs.
    fn check_support(primes: &[u64], count: usize, height: u64) {
        let solutions = solve_s_unit(primes).unwrap();
        assert_eq!(solutions.len(), count, "{primes:?}");
        let max_denominator = solutions.iter().map(|(u, _)| u.denom()).max();
        assert_eq!(max_denominator, Some(&BigInt::from(height)));
        assert!(solutions.windows(2).all(|pair| pair[0] < pair[1]));
        let pairs: std::collections::HashSet<_> = solutions.iter().cloned().collect();
        for (u, v) in &solutions {
            assert!((u + v).is_one());
            assert!(pairs.contains(&(v.clone(), u.clone())));
            assert!(pairs.contains(&(u.recip(), -v / u)));
            for n in [u.numer(), v.numer(), u.denom(), v.denom()] {
                let mut rest = n.magnitude().clone();
                assert!(!rest.is_zero());
                for &p in primes {
                    while (&rest % p).is_zero() {
                        rest /= p;
                    }
                }
                assert!(rest.is_one());
            }
        }
        let mut smooth = [false; 513];
        smooth[1] = true;
        for n in 2_usize..=512 {
            smooth[n] = primes
                .iter()
                .any(|&p| n.is_multiple_of(p as usize) && smooth[n / p as usize]);
        }
        for c in 2usize..=512 {
            for a in 1..c {
                if smooth[c] && smooth[a] && smooth[c - a] && a.gcd(&c) == 1 {
                    let u = BigRational::new(a.into(), c.into());
                    let v = BigRational::new((c - a).into(), c.into());
                    assert!(pairs.contains(&(u, v)), "{primes:?}: {a} + {} = {c}", c - a);
                }
            }
        }
    }

    #[test]
    fn explicit_support_precision_and_cancellation_stop_the_search() {
        let primes = &[2, 3, 5, 7, 11, 13];
        for limits in [
            SUnitLimits::unbounded().with_max_primes(5),
            SUnitLimits::unbounded().with_max_padic_digits(2),
        ] {
            assert!(matches!(
                solve_s_unit_with_limits(primes, limits),
                Err(AntError::ResourceLimit(_))
            ));
        }
        let cancelled =
            symrs_core::with_timeout(std::time::Duration::ZERO, || solve_s_unit(primes));
        assert!(matches!(cancelled, Err(AntError::Cancelled(_))));
    }

    #[test]
    fn budget_exhaustion_never_returns_a_partial_orbit() {
        let limits = SUnitLimits::default().with_max_candidates(1);
        assert_eq!(solve_s_unit_with_limits(&[2], limits).unwrap().len(), 3);
        assert!(matches!(
            solve_s_unit_with_limits(&[2, 3], limits),
            Err(AntError::ResourceLimit(_))
        ));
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
