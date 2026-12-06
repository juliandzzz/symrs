//! A 2-descent upper bound from even ideal valuations in an irreducible cubic.

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::cmp::Ordering;
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_algebra::modular::Zp64;

use super::super::{KodairaSymbol, MinimalModel, enclosure::Ball};
use crate::Result;
use crate::number_field::{
    IntegralIdeal, NumberField, NumberFieldElement, class_group::class_group,
};

impl MinimalModel {
    pub(in crate::elliptic) fn cubic_rank_bound(&self) -> Result<Option<u32>> {
        let [a1, a2, a3, a4, a6] = self.curve().coefficients();
        if !a1.is_zero()
            || a3.numer() % 2_u32 == BigInt::ZERO
            || self
                .bad_reductions()?
                .iter()
                .any(|(p, r)| *p == 2 || !matches!(r.kodaira, KodairaSymbol::I(k) if k % 2 == 1))
        {
            return Ok(None);
        }
        // θ = 2*x(T), T a nonzero 2-torsion point. Eisenstein at 2 makes
        // K = Q(θ) cubic with exactly one prime above 2 of residue degree one.
        // The descent image is x−θ/2, with square norm. At odd good primes any
        // integral x meets at most one simple linear root. At I_odd bad primes
        // the double root belongs to a ramified quadratic factor and the simple
        // root to a distinct linear factor. Hence only one residue-degree-one
        // valuation can contribute, and it is even. Nonintegral x has even
        // negative valuation; at 2 evenness follows directly from the norm.
        let field = NumberField::new(vec![
            a6.numer() * 8 + a3.numer().pow(2) * 2,
            a4.numer() * 4,
            a2.numer() * 2,
            BigInt::one(),
        ])?;
        let (real, complex) = field.signature();
        let result = if real == 1 {
            let class_rank = class_group(&field)?
                .invariant_factors()
                .iter()
                .filter(|n| (*n % 2_u32).is_zero())
                .count();
            if class_rank == 0 {
                usize::from(!norm_one_unit_excluded_at_two(&field)?)
            } else {
                real + complex - 1 + class_rank
            }
        } else {
            real_cubic_bound(&field)?
        };
        Ok(Some(result as u32))
    }
}

fn real_cubic_bound(field: &NumberField) -> Result<usize> {
    let bound = ((field.discriminant().magnitude() * BigUint::from(4_u32)).sqrt() / 9_u32).to_u64();
    let Some(bound @ 1..=64) = bound else {
        return Err(crate::AntError::ResourceLimit(
            "cubic descent Minkowski bound",
        ));
    };
    let mut pending = Vec::<IntegralIdeal>::new();
    for p in (2..=bound).filter(|&p| Zp64::new(p).is_some()) {
        pending.extend(
            field
                .prime_decomposition(p)?
                .into_iter()
                .map(|r| r.ideal().clone())
                .filter(|p| p.norm() <= &BigInt::from(bound)),
        );
    }
    let root = smallest_root(field)?;
    let mut sign_constraint = false;
    for a in -4..=4 {
        for b in -4..=4 {
            for c in -2..=2 {
                if pending.is_empty() && sign_constraint {
                    return Ok(1);
                }
                let element = field.integral_element(&[a.into(), b.into(), c.into()])?;
                let norm = element.norm();
                let abs_norm = norm.abs();
                pending.retain(|p| {
                    abs_norm.numer() != p.norm()
                        || !p.contains(&element).expect("same number field")
                });
                // x−θ/2 is positive at the least real root for every real point.
                // A norm-one unit with negative sign there gives an independent constraint.
                if !sign_constraint
                    && norm.is_one()
                    && let Some(root) = &root
                {
                    let value = element
                        .coefficients()
                        .iter()
                        .rev()
                        .fold(Ball::integer(0, root.precision()), |v, c| {
                            v.mul(root).add(&Ball::rational(c, root.precision()))
                        });
                    sign_constraint = value.sign() == Some(Ordering::Less);
                }
            }
        }
    }
    Ok(2 + pending.len() - usize::from(sign_constraint))
}

fn smallest_root(field: &NumberField) -> Result<Option<Ball>> {
    let coefficients: Vec<_> = field
        .polynomial()
        .iter()
        .cloned()
        .map(BigRational::from_integer)
        .collect();
    let [c, b, a, _lead] = coefficients.as_slice() else {
        unreachable!("cubic extension")
    };
    let precision = BinaryPrecision::new(80)?;
    let a_interval = Ball::rational(a, precision);
    let critical = a_interval
        .neg()
        .sub(&Ball::rational(&(a * a - b * BigInt::from(3)), precision).sqrt()?)
        .div_int(3);
    let cubic = |x: &BigRational| ((x + a) * x + b) * x + c;
    let mut hi = critical.endpoints().0;
    if !cubic(&hi).is_positive() {
        return Ok(None);
    }
    let mut lo = -(a.abs().max(b.abs()).max(c.abs()) + BigInt::one());
    for _ in 0..64 {
        let mid = (&lo + &hi) / BigInt::from(2);
        if cubic(&mid).is_positive() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(Some(
        Ball::rational(&lo, precision).hull(&Ball::rational(&hi, precision)),
    ))
}

fn norm_one_unit_excluded_at_two(field: &NumberField) -> Result<bool> {
    // The rank-one norm-one units have one nontrivial square class. Finding
    // a local obstruction for any such unit avoids computing a fundamental unit.
    // Lift small residues in the maximal order modulo the power order,
    // centring each lift to handle badly skewed integral bases.
    for seed in field.integral_basis() {
        for k in 1..=128 {
            let base: Vec<_> = seed
                .iter()
                .map(|c| {
                    let value = c * BigInt::from(k);
                    &value - value.round()
                })
                .collect();
            for a in -1..=1 {
                for b in -1..=1 {
                    for c in -1..=1 {
                        let unit = field.element(vec![
                            &base[0] + BigInt::from(a),
                            &base[1] + BigInt::from(b),
                            &base[2] + BigInt::from(c),
                        ])?;
                        let norm = unit.norm();
                        if !norm.abs().is_one() {
                            continue;
                        }
                        let mut u = residue(&unit);
                        if norm.is_negative() {
                            u = u.map(|c| (-c).rem_euclid(8));
                        }
                        if excluded_at_two(field, u) {
                            return Ok(true);
                        }
                    }
                }
            }
        }
    }
    Ok(false)
}

fn excluded_at_two(field: &NumberField, unit: [i32; 3]) -> bool {
    let polynomial = field.polynomial();
    let reduce = |n: &BigInt| (n % 16_i32).to_i32().expect("small residue").rem_euclid(16);
    let [c, b, a] = std::array::from_fn(|i| reduce(&polynomial[i]));
    let mul = |left, right| multiply(left, right, [c, b, a]);
    let mut squares = [[[false; 8]; 8]; 8];
    for i in [1, 3, 5, 7] {
        for j in 0..8 {
            for k in 0..8 {
                let [x, y, z] = mul([i, j, k], [i, j, k]);
                squares[x as usize][y as usize][z as usize] = true;
            }
        }
    }
    let square = |[x, y, z]: [i32; 3]| {
        squares[x.rem_euclid(8) as usize][y.rem_euclid(8) as usize][z.rem_euclid(8) as usize]
    };
    if square(unit) {
        return false;
    }
    // The local image has size two since E(Q₂)[2]=0. Exhibit its generator
    // using an x with square discriminant and test equality modulo local squares.
    let mut samples = (0_i32..8)
        .filter(|&x| (4 * x.pow(3) + 2 * a * x * x + b * x + c / 2).rem_euclid(8) == 1)
        .map(|x| [c / 2, b / 2, a / 2 + x])
        .collect::<Vec<_>>();
    samples.extend(
        [1_i32, 3, 5, 7]
            .into_iter()
            .filter(|&x| (x.pow(3) + 2 * a * x * x).rem_euclid(8) == 1)
            .map(|x| [x, -2, 0]),
    );
    samples.push([1, 0, 0]);
    samples
        .into_iter()
        .find(|&sample| !square(sample))
        .is_some_and(|sample| !square(mul(sample, unit)))
}

fn residue(element: &NumberFieldElement) -> [i32; 3] {
    std::array::from_fn(|i| {
        let c = &element.coefficients()[i];
        let rem = |n: &BigInt| (n % 8_i32).to_i32().expect("small residue");
        let den = rem(c.denom());
        assert!(den % 2 != 0, "Eisenstein basis is maximal at 2");
        (rem(c.numer()) * den).rem_euclid(8)
    })
}

fn multiply(a: [i32; 3], b: [i32; 3], polynomial: [i32; 3]) -> [i32; 3] {
    let mut out = [0; 5];
    for (i, u) in a.into_iter().enumerate() {
        for (j, v) in b.into_iter().enumerate() {
            out[i + j] += u * v;
        }
    }
    for i in (3..=4).rev() {
        for j in 0..3 {
            out[i - 3 + j] -= out[i] * polynomial[j];
        }
    }
    [
        out[0].rem_euclid(8),
        out[1].rem_euclid(8),
        out[2].rem_euclid(8),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elliptic::WeierstrassCurve;

    #[test]
    fn cubic_descent_on_11a1() {
        let curve = WeierstrassCurve::from_integers([0, -1, 1, -10, -20]).unwrap();
        let model = MinimalModel::new(&curve).unwrap();
        assert_eq!(model.cubic_rank_bound().unwrap(), Some(0));
    }
}
