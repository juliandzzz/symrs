//! Real Gauss periods for the odd part of a constructible circular angle.

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive};
use symrs_algebra::ball::{ComplexBall, ComplexGrid, ComplexGridBall, RealBall};
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_algebra::ntheory::{mod_inverse, primitive_root};
use symrs_algebra::number_theory::is_prime_u64;
use symrs_core::check_cancelled;

use crate::Expr;

/// Reduce to [0, π] before each halving. The quadrant fixes the sign exactly,
/// including the zero at π/2, even for arbitrarily large integer multiples.
pub(super) fn cosine(angle: &BigRational) -> Option<Expr> {
    let mut n = angle.denom().clone();
    let mut k = angle.numer().mod_floor(&(&n << 1));
    if k > n {
        k = (&n << 1) - k;
    }
    let mut negative = Vec::new();
    while n.is_even() {
        check_cancelled().ok()?;
        n >>= 1;
        negative.push(k > n);
        if k > n {
            k = (&n << 1) - k;
        }
    }
    let mut value = odd_cosine(&k, &n)?;
    for negate in negative.into_iter().rev() {
        check_cancelled().ok()?;
        value = square_root(half(Expr::integer(1) + value))?;
        if negate {
            value = -value;
        }
    }
    Some(value)
}

/// Write kπ/n = kπ + Σ 2π j_p/p (mod 2π) by CRT, so j_p = k/(2n/p) mod p.
fn odd_cosine(k: &BigInt, n: &BigInt) -> Option<Expr> {
    let mut cosine = Expr::integer(if k.is_odd() { -1 } else { 1 });
    let mut sine = Expr::integer(0);
    let primes = fermat_factors(n)?;
    for p in &primes {
        let modulus = BigInt::from(*p);
        let inverse = mod_inverse(&((n / &modulus) << 1), &modulus)?;
        let j = (k * inverse).mod_floor(&modulus).to_usize()?;
        let c = prime_cosine(*p, j)?;
        if primes.len() == 1 {
            return Some(cosine * c);
        }
        let mut s = square_root(Expr::integer(1) - Expr::pow(c.clone(), 2).ok()?)?;
        if j > p / 2 {
            s = -s;
        }
        (cosine, sine) = (&cosine * &c - &sine * &s, sine * c + cosine * s);
    }
    Some(cosine)
}

// Validate all factors before constructing an expensive partial result.
// Every odd prime divisor must be 1 + 2^(2^i), with multiplicity one.
fn fermat_factors(n: &BigInt) -> Option<Vec<usize>> {
    let mut primes = Vec::new();
    let mut rest = n.clone();
    let mut gap = 2_u64;
    while !rest.is_one() {
        check_cancelled().ok()?;
        let p = gap.checked_add(1)?;
        if BigInt::from(p) > rest {
            return None;
        }
        if rest.is_multiple_of(&p.into()) {
            if !is_prime_u64(p) {
                return None;
            }
            rest /= p;
            primes.push(usize::try_from(p).ok()?);
        }
        if !rest.is_one() {
            gap = gap.checked_mul(gap)?;
        }
    }
    Some(primes)
}

pub(super) fn square_root(radicand: Expr) -> Option<Expr> {
    if radicand.as_rational().is_some() {
        return Expr::pow_rational(radicand, BigRational::new(1.into(), 2.into())).ok();
    }
    // Nonnegativity is proved by construction. Avoid guards on constant
    // subexpressions: propagating them would expand the shared period DAG.
    Some(Expr::apply("sqrt", [radicand]))
}

fn half(value: Expr) -> Expr {
    Expr::rational(1, 2).expect("nonzero denominator") * value
}

/// P_d(i) = Σ_{a ≡ i mod d} ζ^(g^a). At width h = (p−1)/2 the two
/// summands are conjugates, hence P_h(log j) = 2 cos(2π j/p).
fn prime_cosine(p: usize, j: usize) -> Option<Expr> {
    let h = p / 2;
    let g = primitive_root(&BigUint::from(p))?.to_usize()?;
    let mut powers = Vec::with_capacity(p - 1);
    let mut logs = vec![0; p];
    let mut x = 1;
    for i in 0..p - 1 {
        check_cancelled().ok()?;
        logs[x] = i;
        powers.push(x);
        x = usize::try_from((x as u128 * g as u128) % p as u128).ok()?;
    }
    let mut periods = Periods {
        products: product_offsets(&powers, &logs)?,
        differences: PeriodDifferences::new(p, &powers[..h])?,
        pairs: vec![None; h],
    };
    Some(half(periods.value(h, logs[j] % h)?))
}

/// In P_{2d}(i) P_{2d}(i+d), group exponent pairs (a,b) by r=b−a.
/// Each r contributes P_{2d}(i + log(1+g^r)). Multiplication of exponents
/// by g^d exchanges the factors, so sibling counts coincide. Keep just the
/// first half of the counts to express the product in the parent basis.
fn product_offsets(powers: &[usize], logs: &[usize]) -> Option<Vec<Vec<(usize, usize)>>> {
    let mut layers = Vec::new();
    let mut d = 1;
    while 2 * d < powers.len() {
        let mut counts = vec![0; d];
        for r in (d..powers.len()).step_by(2 * d) {
            check_cancelled().ok()?;
            let offset = logs[1 + powers[r]] % (2 * d);
            if offset < d {
                counts[offset] += 1;
            }
        }
        layers.push(
            counts
                .into_iter()
                .enumerate()
                .filter(|&(_, count)| count != 0)
                .collect(),
        );
        d *= 2;
    }
    Some(layers)
}

struct Periods {
    products: Vec<Vec<(usize, usize)>>,
    differences: PeriodDifferences,
    pairs: Vec<Option<[Expr; 2]>>,
}

impl Periods {
    // Memoize sibling pairs; a single final angle needs only a sparse subset
    // of the fine layers. Index d+i is the parent of 2d-cosets i and i+d.
    fn value(&mut self, width: usize, index: usize) -> Option<Expr> {
        if width == 1 {
            return Some(Expr::integer(-1));
        }
        let d = width / 2;
        let i = index % d;
        let id = d + i;
        if let Some(pair) = &self.pairs[id] {
            return Some(pair[index / d].clone());
        }
        check_cancelled().ok()?;
        let sum = self.value(d, i)?;
        let level = d.trailing_zeros() as usize;
        let mut terms = Vec::with_capacity(self.products[level].len());
        for j in 0..self.products[level].len() {
            let (offset, count) = self.products[level][j];
            terms.push(Expr::integer(count) * self.value(d, (i + offset) % d)?);
        }
        let discriminant = Expr::pow(sum.clone(), 2).ok()? - Expr::integer(4) * Expr::add(terms);
        let mut difference = square_root(discriminant)?;
        if !self.differences.left_larger(id)? {
            difference = -difference;
        }
        let pair = [
            half(sum.clone() + difference.clone()),
            half(sum - difference),
        ];
        let value = pair[index / d].clone();
        self.pairs[id] = Some(pair);
        Some(value)
    }
}

/// Enclose period differences independently of their radical expressions.
/// Disjoint cosets give unequal sums by linear independence of ζ,…,ζ^(p−1).
struct PeriodDifferences {
    grid: ComplexGrid,
    precision: BinaryPrecision,
    values: Vec<ComplexGridBall>,
}

impl PeriodDifferences {
    fn new(p: usize, representatives: &[usize]) -> Option<Self> {
        let mut bits = 64_u32;
        'refine: loop {
            let precision = BinaryPrecision::new(bits).ok()?;
            let grid = ComplexGrid::new(bits);
            let mut values = vec![ComplexGridBall::default(); representatives.len()];
            if values.len() > 1 {
                let mut row = cosine_row(p, representatives, precision, &grid)?;
                while row.len() > 1 {
                    let d = row.len() / 2;
                    let (left, right) = row.split_at_mut(d);
                    for (i, (a, b)) in left.iter_mut().zip(right).enumerate() {
                        check_cancelled().ok()?;
                        let mut difference = b.clone();
                        difference.negate();
                        difference.add(a);
                        // All centers are real. Require |center| > radius even
                        // before projecting the demanded differences to real balls.
                        if difference.lower() <= BigInt::ZERO {
                            bits = bits.checked_mul(2)?;
                            continue 'refine;
                        }
                        values[d + i] = difference;
                        a.add(b);
                    }
                    row.truncate(d);
                }
            }
            return Some(Self {
                grid,
                precision,
                values,
            });
        }
    }

    fn left_larger(&self, id: usize) -> Option<bool> {
        let enclosure = self.grid.rectangle(&self.values[id], self.precision).ok()?;
        let real = enclosure.real();
        (!real.contains_zero()).then(|| real.is_strictly_positive())
    }
}

/// The balanced Chebyshev recurrence C_{a+b} = C_a C_b − C_{a−b},
/// C_a = 2 cos(2πa/p), needs one trigonometric enclosure and logarithmic
/// dependency depth. Keep it on a common dyadic grid until sign selection
/// to avoid rational gcds at every multiply and add.
fn cosine_row(
    p: usize,
    representatives: &[usize],
    precision: BinaryPrecision,
    grid: &ComplexGrid,
) -> Option<Vec<ComplexGridBall>> {
    let first = RealBall::pi(precision)
        .ok()?
        .mul_int(2)
        .div_int(p)
        .ok()?
        .cos()
        .ok()?
        .mul_int(2);
    let mut values = Vec::with_capacity(representatives.len() + 1);
    values.extend([
        grid.identity().scaled(2),
        grid.enclose(&ComplexBall::from_real(first)),
    ]);
    let mut subtract = [values[0].clone(), values[1].clone()];
    for term in &mut subtract {
        term.negate();
    }
    for k in 2..=representatives.len() {
        check_cancelled().ok()?;
        let mut next = grid.product(&values[k / 2], &values[k.div_ceil(2)]);
        next.add(&subtract[k % 2]);
        values.push(next);
    }
    Some(
        representatives
            .iter()
            .map(|&x| values[x.min(p - x)].clone())
            .collect(),
    )
}
