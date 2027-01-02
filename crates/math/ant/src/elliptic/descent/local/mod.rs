//! Local square-class sieve for w² = d u⁴ + a u² v² + c v⁴, dc = b.

use std::collections::BTreeMap;

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::ntheory::{jacobi_symbol, sqrt_mod};
use symrs_core::check_cancelled;

use super::DescentObstruction;
use crate::Result;

pub(super) struct LocalSieve {
    prime: BigUint,
    bound: Option<BigUint>,
    obstructions: BTreeMap<(bool, u8), Option<BigUint>>,
}

impl LocalSieve {
    pub(super) fn new(prime: BigUint, bound: Option<u32>) -> Self {
        Self {
            prime,
            bound: bound.map(BigUint::from),
            obstructions: BTreeMap::new(),
        }
    }

    pub(super) fn obstruction(
        &mut self,
        d: &BigInt,
        a: &BigInt,
        c: &BigInt,
    ) -> Result<Option<DescentObstruction>> {
        // d is squarefree. Changing d by a unit square just rescales the
        // primitive coordinates by units, so at most 4 (at 2: 8) calls per image.
        let p = BigInt::from(self.prime.clone());
        let ramified = d.is_multiple_of(&p);
        let unit = if ramified { d / &p } else { d.clone() };
        let character = if self.prime.bit(0) {
            u8::from(is_square_unit(&unit, &self.prime))
        } else {
            unit.mod_floor(&BigInt::from(8)).to_u8().unwrap()
        };
        let entry = self.obstructions.entry((ramified, character));
        let modulus = match entry {
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::btree_map::Entry::Vacant(e) => {
                let value = if self.prime.bit(0) {
                    odd_obstruction(d, a, c, &p, self.bound.as_ref())?
                } else {
                    dyadic_obstruction(d, a, c, self.bound.as_ref())?
                };
                e.insert(value)
            }
        };
        Ok(modulus.as_ref().map(|m| DescentObstruction::PrimePower {
            prime: self.prime.clone(),
            modulus: m.clone(),
        }))
    }
}

fn is_square_unit(value: &BigInt, p: &BigUint) -> bool {
    jacobi_symbol(value, p) == Some(1)
}

// Split P¹(Q_p) by the valuation of u/v, including the two end charts.
// On each annulus divide out the content p^e. Once the constant dominates,
// all deeper annuli have the same square class.
fn odd_obstruction(
    d: &BigInt,
    a: &BigInt,
    c: &BigInt,
    p: &BigInt,
    bound: Option<&BigUint>,
) -> Result<Option<BigUint>> {
    let mut obstruction = BigUint::one();
    let p2 = p * p;
    let p4 = &p2 * &p2;
    for (leading, constant) in [(d, c), (c, d)] {
        let mut x = leading.clone();
        let mut y = a.clone();
        let mut z = constant.clone();
        let mut odd = false;
        let mut scale = p.magnitude().clone();
        loop {
            check_cancelled()?;
            while x.is_multiple_of(p) && y.is_multiple_of(p) && z.is_multiple_of(p) {
                check_cancelled()?;
                x /= p;
                y /= p;
                z /= p;
                odd = !odd;
                scale *= p.magnitude();
                if bound.is_some_and(|b| scale > *b) {
                    return Ok(None);
                }
            }
            let mut modulus = scale.clone();
            if unit_solution(&x, &y, &z, odd, p, &mut modulus)?
                || bound.is_some_and(|b| modulus > *b)
            {
                return Ok(None);
            }
            obstruction = obstruction.max(modulus);
            if x.is_multiple_of(p) && y.is_multiple_of(p) {
                break;
            }
            x *= &p4;
            y *= &p2;
        }
    }
    Ok(Some(obstruction))
}

// Test the primitive quartic x t^4 + y t² + z on units. For odd content
// valuation we need a root mod p; for even content a square suffices.
fn unit_solution(
    x: &BigInt,
    y: &BigInt,
    z: &BigInt,
    odd: bool,
    p: &BigInt,
    modulus: &mut BigUint,
) -> Result<bool> {
    let prime = p.magnitude();
    let square = |n: &BigInt| is_square_unit(n, prime);
    if x.is_multiple_of(p) || z.is_multiple_of(p) {
        let (a, b) = if x.is_multiple_of(p) { (y, z) } else { (x, y) };
        if a.is_multiple_of(p) {
            return Ok(!odd && square(b));
        }
        if b.is_multiple_of(p) {
            return Ok(!odd && square(a));
        }
        // A nondegenerate conic w² = a t² + b has at least p−1 affine
        // points, at most two with t=0. For p=3 there is one unit square.
        return Ok(if odd {
            square(&(-a * b))
        } else {
            p != &BigInt::from(3) || jacobi_symbol(&(a + b), prime) != Some(-1)
        });
    }
    let delta = y * y - x * z * 4_u32;
    if !delta.is_multiple_of(p) {
        if !odd {
            // A square endpoint gives a solution in another annulus. Otherwise
            // the smooth genus-one reduction has a unit point by Hasse.
            return Ok(true);
        }
        let Some(root) = sqrt_mod(delta.mod_floor(p).magnitude(), prime) else {
            return Ok(false);
        };
        let root = BigInt::from(root);
        let scale = x * 2_u32;
        return Ok(square(&((&root - y) * &scale)) || square(&((-root - y) * scale)));
    }
    if !odd && square(x) {
        return Ok(true);
    }
    if !square(&(-y * x * 2_u32)) {
        return Ok(false);
    }
    // At a double root, s=2xt²+y runs over p Z_p by Hensel. The equation
    // becomes 4x w² = p^(e mod 2) (s²−Δ). For nonsquare x the unramified
    // norm has even valuation. With odd e, compare s² and Δ directly.
    let mut unit = delta;
    let mut odd_valuation = false;
    while unit.is_multiple_of(p) {
        check_cancelled()?;
        unit /= p;
        odd_valuation = !odd_valuation;
        *modulus *= prime;
    }
    Ok(if !odd {
        !odd_valuation
    } else if odd_valuation {
        square(&(-unit * x))
    } else {
        square(&unit)
    })
}

// Search only unresolved 2-adic balls. A nonzero value is a square once
// its valuation is even and its odd part is 1 mod 8. Hensel handles roots.
fn dyadic_obstruction(
    d: &BigInt,
    a: &BigInt,
    c: &BigInt,
    bound: Option<&BigUint>,
) -> Result<Option<BigUint>> {
    let mut precision = 1_u64;
    let mut pending = vec![
        (d, c, BigInt::zero(), 1_u64),
        (d, c, BigInt::one(), 1),
        (c, d, BigInt::zero(), 1),
    ];
    while let Some((x, z, t, k)) = pending.pop() {
        check_cancelled()?;
        let t2 = &t * &t;
        let value = (x * &t2 + a) * &t2 + z;
        let Some(v) = value.trailing_zeros() else {
            return Ok(None);
        };
        // Taylor coefficients on t + 2^k Z₂ often fix many more than k bits,
        // especially near a multiple root of the reduction.
        let derivative = (&t2 * x * 2_u32 + a) * &t * 2_u32;
        if derivative.trailing_zeros().is_some_and(|r| v > 2 * r) {
            return Ok(None);
        }
        let terms = [derivative, &t2 * x * 6_u32 + a, &t * x * 4_u32, x.clone()];
        let known = terms
            .iter()
            .enumerate()
            .filter_map(|(i, coeff)| coeff.trailing_zeros().map(|r| r + (i as u64 + 1) * k))
            .min()
            .expect("nonzero quartic coefficient");
        let limit = bound.map_or(u64::MAX, |b| b.bits() - 1);
        let bits = known.min(limit);
        precision = precision.max(bits);
        if v < bits {
            if v % 2 == 1
                || (bits - v >= 2 && value.bit(v + 1))
                || (bits - v >= 3 && value.bit(v + 2))
            {
                continue;
            }
            if bits - v >= 3 {
                return Ok(None);
            }
        }
        if bits == limit {
            return Ok(None);
        }
        pending.push((x, z, &t + (BigInt::one() << k), k + 1));
        pending.push((x, z, t, k + 1));
    }
    Ok(Some(BigUint::one() << precision))
}
