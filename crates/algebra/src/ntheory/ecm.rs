//! Pollard p-1 and Montgomery-curve Lenstra ECM integer splitting.

use std::collections::HashMap;

use num_bigint::BigUint;
use num_traits::{One, Zero};

use super::primes::sieve_primes;

const STAGE2_D: u64 = 210;
const POLL_BATCH: usize = 64;

#[derive(Clone)]
struct MontPoint {
    x: BigUint,
    z: BigUint,
}

/// Splits an odd composite `n > u64::MAX` using Pollard p-1 followed by
/// escalating Montgomery-curve Lenstra ECM (Stage 1 + Stage 2).
pub(super) fn split_composite<E>(
    n: &BigUint,
    poll: &impl Fn() -> Result<(), E>,
) -> Result<BigUint, E> {
    if let Some(factor) = pollard_p_minus_1(n, 4_000, 80_000, poll)? {
        return Ok(factor);
    }
    let mut b1 = 2_000_u64;
    let mut b2 = 40_000_u64;
    let mut curves = 12_u64;
    let mut sigma = 6_u64;
    loop {
        let primes = sieve_primes(b2);
        for _ in 0..curves {
            poll()?;
            if let Some(factor) = ecm_curve(n, sigma, b1, b2, &primes, poll)? {
                return Ok(factor);
            }
            sigma = sigma.wrapping_add(1).max(6);
        }
        b1 = b1.saturating_mul(2);
        b2 = b2.saturating_mul(2);
        curves = (curves.saturating_mul(3) / 2).max(16);
    }
}

fn pollard_p_minus_1<E>(
    n: &BigUint,
    b1: u64,
    b2: u64,
    poll: &impl Fn() -> Result<(), E>,
) -> Result<Option<BigUint>, E> {
    let primes = sieve_primes(b2);
    let one = BigUint::one();
    let mut a = BigUint::from(2_u32) % n;
    let mut stage1_end = 0_usize;
    for (index, &prime) in primes.iter().enumerate() {
        if prime > b1 {
            stage1_end = index;
            break;
        }
        let power = max_prime_power(prime, b1);
        a = a.modpow(&BigUint::from(power), n);
        if index.is_multiple_of(POLL_BATCH) {
            poll()?;
            if let Some(factor) = proper_divisor(sub_mod(&a, &one, n), n) {
                return Ok(Some(factor));
            }
        }
        stage1_end = index + 1;
    }
    let g = gcd_unsigned(sub_mod(&a, &one, n), n);
    if !g.is_one() && &g != n {
        return Ok(Some(g));
    }
    if &g == n || a.is_zero() || a.is_one() || stage1_end >= primes.len() {
        return Ok(None);
    }
    let mut prev_p = primes[stage1_end];
    let mut cur = a.modpow(&BigUint::from(prev_p), n);
    let mut diff_cache: HashMap<u64, BigUint> = HashMap::new();
    let mut acc = sub_mod(&cur, &one, n);
    for (step_idx, &prime) in primes[stage1_end + 1..].iter().enumerate() {
        let delta = prime - prev_p;
        let step = diff_cache
            .entry(delta)
            .or_insert_with(|| a.modpow(&BigUint::from(delta), n));
        cur = mul_mod(&cur, step, n);
        acc = mul_mod(&acc, &sub_mod(&cur, &one, n), n);
        prev_p = prime;
        if step_idx.is_multiple_of(POLL_BATCH) {
            poll()?;
            let g = gcd_unsigned(acc.clone(), n);
            if !g.is_one() {
                return Ok((&g != n).then_some(g));
            }
            acc = BigUint::one();
        }
    }
    Ok(proper_divisor(acc, n))
}

fn ecm_curve<E>(
    n: &BigUint,
    sigma: u64,
    b1: u64,
    b2: u64,
    primes: &[u64],
    poll: &impl Fn() -> Result<(), E>,
) -> Result<Option<BigUint>, E> {
    let (mut q, a24) = match suyama_curve(n, sigma) {
        CurveInit::Ready(point, a24) => (point, a24),
        CurveInit::Factor(factor) => return Ok(Some(factor)),
        CurveInit::Degenerate => return Ok(None),
    };
    let mut stage1_end = 0_usize;
    for (index, &prime) in primes.iter().enumerate() {
        if prime > b1 {
            stage1_end = index;
            break;
        }
        let power = max_prime_power(prime, b1);
        q = xmul(power, &q, &a24, n);
        if index.is_multiple_of(POLL_BATCH) {
            poll()?;
            let g = gcd_unsigned(q.z.clone(), n);
            if !g.is_one() {
                return Ok((&g != n).then_some(g));
            }
        }
        stage1_end = index + 1;
    }
    let g = gcd_unsigned(q.z.clone(), n);
    if !g.is_one() {
        return Ok((&g != n).then_some(g));
    }
    if stage1_end >= primes.len() {
        return Ok(None);
    }
    ecm_stage2(n, &q, &a24, b1, b2, &primes[stage1_end..], poll)
}

enum CurveInit {
    Ready(MontPoint, BigUint),
    Factor(BigUint),
    Degenerate,
}

fn suyama_curve(n: &BigUint, sigma: u64) -> CurveInit {
    let s = BigUint::from(sigma) % n;
    let u = sub_mod(&sq_mod(&s, n), &(BigUint::from(5_u32) % n), n);
    let v = mul_mod(&(BigUint::from(4_u32) % n), &s, n);
    let u3 = mul_mod(&sq_mod(&u, n), &u, n);
    let v3 = mul_mod(&sq_mod(&v, n), &v, n);
    let diff = sub_mod(&v, &u, n);
    let diff3 = mul_mod(&sq_mod(&diff, n), &diff, n);
    let three_u_plus_v = add_mod(&mul_mod(&(BigUint::from(3_u32) % n), &u, n), &v, n);
    let num = mul_mod(&diff3, &three_u_plus_v, n);
    let den = mul_mod(&(BigUint::from(16_u32) % n), &mul_mod(&u3, &v, n), n);
    if den.is_zero() {
        return CurveInit::Degenerate;
    }
    match den.modinv(n) {
        Some(inv) => CurveInit::Ready(MontPoint { x: u3, z: v3 }, mul_mod(&num, &inv, n)),
        None => match proper_divisor(den, n) {
            Some(factor) => CurveInit::Factor(factor),
            None => CurveInit::Degenerate,
        },
    }
}

fn ecm_stage2<E>(
    n: &BigUint,
    q: &MontPoint,
    a24: &BigUint,
    b1: u64,
    b2: u64,
    stage2_primes: &[u64],
    poll: &impl Fn() -> Result<(), E>,
) -> Result<Option<BigUint>, E> {
    // Baby steps S[r] = r*Q for odd 1 <= r <= D/2 coprime to D = 210.
    let half_d = (STAGE2_D / 2) as usize;
    let mut baby: Vec<Option<MontPoint>> = vec![None; half_d + 1];
    let q2 = xdbl(q, a24, n);
    let mut prev = q.clone();
    let mut cur = xadd(&q2, q, q, n); // 3*Q
    baby[1] = Some(q.clone());
    let mut r = 3_usize;
    while r <= half_d {
        if gcd_u64(r as u64, STAGE2_D) == 1 {
            baby[r] = Some(cur.clone());
        }
        let next = xadd(&cur, &q2, &prev, n);
        prev = cur;
        cur = next;
        r += 2;
    }

    let step = xmul(STAGE2_D, q, a24, n);
    let k_min = (b1 / STAGE2_D).max(1);
    let k_max = (b2 + STAGE2_D / 2) / STAGE2_D;
    let mut giant_prev = xmul(k_min - 1, &step, a24, n);
    let mut giant = xmul(k_min, &step, a24, n);
    let mut p_idx = 0_usize;
    let mut acc = BigUint::one();

    for k in k_min..=k_max {
        let center = k * STAGE2_D;
        let upper = center + STAGE2_D / 2;
        while p_idx < stage2_primes.len() && stage2_primes[p_idx] <= upper {
            let prime = stage2_primes[p_idx];
            p_idx += 1;
            let dist = prime.abs_diff(center) as usize;
            if let Some(bpt) = baby.get(dist).and_then(|slot| slot.as_ref()) {
                let cross = sub_mod(
                    &mul_mod(&giant.x, &bpt.z, n),
                    &mul_mod(&giant.z, &bpt.x, n),
                    n,
                );
                acc = mul_mod(&acc, &cross, n);
            }
        }
        if (k - k_min).is_multiple_of(32) {
            poll()?;
            let g = gcd_unsigned(acc.clone(), n);
            if !g.is_one() {
                return Ok((&g != n).then_some(g));
            }
            acc = BigUint::one();
        }
        if k < k_max {
            let next = if k == 1 {
                xdbl(&giant, a24, n)
            } else {
                xadd(&giant, &step, &giant_prev, n)
            };
            giant_prev = giant;
            giant = next;
        }
    }
    Ok(proper_divisor(acc, n))
}

fn xdbl(p: &MontPoint, a24: &BigUint, n: &BigUint) -> MontPoint {
    let u = add_mod(&p.x, &p.z, n);
    let v = sub_mod(&p.x, &p.z, n);
    let u2 = sq_mod(&u, n);
    let v2 = sq_mod(&v, n);
    let diff = sub_mod(&u2, &v2, n);
    let x = mul_mod(&u2, &v2, n);
    let z = mul_mod(&diff, &add_mod(&v2, &mul_mod(a24, &diff, n), n), n);
    MontPoint { x, z }
}

fn xadd(p: &MontPoint, q: &MontPoint, diff: &MontPoint, n: &BigUint) -> MontPoint {
    let u = mul_mod(&sub_mod(&p.x, &p.z, n), &add_mod(&q.x, &q.z, n), n);
    let v = mul_mod(&add_mod(&p.x, &p.z, n), &sub_mod(&q.x, &q.z, n), n);
    let sum = add_mod(&u, &v, n);
    let delta = sub_mod(&u, &v, n);
    let x = mul_mod(&diff.z, &sq_mod(&sum, n), n);
    let z = mul_mod(&diff.x, &sq_mod(&delta, n), n);
    MontPoint { x, z }
}

fn xmul(k: u64, p: &MontPoint, a24: &BigUint, n: &BigUint) -> MontPoint {
    if k == 0 {
        return MontPoint {
            x: BigUint::one(),
            z: BigUint::zero(),
        };
    }
    if k == 1 {
        return p.clone();
    }
    let mut r0 = p.clone();
    let mut r1 = xdbl(p, a24, n);
    let top = 63 - k.leading_zeros();
    for bit in (0..top).rev() {
        if (k >> bit) & 1 == 0 {
            r1 = xadd(&r0, &r1, p, n);
            r0 = xdbl(&r0, a24, n);
        } else {
            r0 = xadd(&r0, &r1, p, n);
            r1 = xdbl(&r1, a24, n);
        }
    }
    r0
}

fn max_prime_power(prime: u64, bound: u64) -> u64 {
    let mut acc = prime;
    while let Some(next) = acc.checked_mul(prime) {
        if next > bound {
            break;
        }
        acc = next;
    }
    acc
}

fn proper_divisor(value: BigUint, n: &BigUint) -> Option<BigUint> {
    let g = gcd_unsigned(value, n);
    (!g.is_one() && &g != n).then_some(g)
}

fn add_mod(a: &BigUint, b: &BigUint, n: &BigUint) -> BigUint {
    let sum = a + b;
    if &sum >= n { sum - n } else { sum }
}

fn sub_mod(a: &BigUint, b: &BigUint, n: &BigUint) -> BigUint {
    if a >= b { a - b } else { n - (b - a) }
}

fn mul_mod(a: &BigUint, b: &BigUint, n: &BigUint) -> BigUint {
    (a * b) % n
}

fn sq_mod(a: &BigUint, n: &BigUint) -> BigUint {
    (a * a) % n
}

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn gcd_unsigned(mut left: BigUint, right: &BigUint) -> BigUint {
    let mut right = right.clone();
    while !right.is_zero() {
        let remainder = left % &right;
        left = right;
        right = remainder;
    }
    left
}
