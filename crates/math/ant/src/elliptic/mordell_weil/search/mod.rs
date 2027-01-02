use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{Signed, Zero};

use super::super::{RationalPoint, WeierstrassCurve};
use crate::Result;

pub(super) fn points(curve: &WeierstrassCurve, height: u32) -> Result<Vec<RationalPoint>> {
    let height = i64::from(height);
    let [a1, a2, a3, a4, a6] = curve.coefficients().each_ref().map(BigRational::numer);
    let mut result = Vec::new();
    for v in 1..=height.isqrt() {
        let v2 = BigInt::from(v * v);
        let v3 = &v2 * v;
        for u in -height..=height {
            symrs_core::check_cancelled()?;
            if u.gcd(&v) != 1 {
                continue;
            }
            let n = BigInt::from(u);
            let rhs = ((&n + a2 * &v2) * &n + a4 * v2.pow(2)) * &n + a6 * v3.pow(2);
            let linear = a1 * &n * v + a3 * &v3;
            let discriminant = linear.pow(2) + rhs * BigInt::from(4);
            if discriminant.is_negative() {
                continue;
            }
            let root = discriminant.sqrt();
            if root.pow(2) != discriminant || (&root - &linear).is_odd() {
                continue;
            }
            let point = RationalPoint::Affine {
                x: BigRational::new(n, v2.clone()),
                y: BigRational::new((root - linear) / 2, v3.clone()),
            };
            result.push(((u.abs().max(v * v), u.abs(), u), point));
        }
    }
    result.sort_unstable_by_key(|(height, _)| *height);
    Ok(result.into_iter().map(|(_, point)| point).collect())
}

pub(super) fn torsion_generators(
    curve: &WeierstrassCurve,
    points: &[RationalPoint],
    factors: &[usize],
) -> Vec<RationalPoint> {
    let Some(&order) = factors.last() else {
        return Vec::new();
    };
    let mut cyclic = Vec::new();
    let generator = points
        .iter()
        .skip(1)
        .find(|point| {
            cyclic.clear();
            let mut current = RationalPoint::Infinity;
            for _ in 0..order {
                cyclic.push(current.clone());
                current = curve.add_points(&current, point);
                if current == RationalPoint::Infinity {
                    break;
                }
            }
            cyclic.len() == order
        })
        .expect("invariant factor exponent of the subgroup");
    if factors.len() == 1 {
        return vec![generator.clone()];
    }
    let other = points
        .iter()
        .find(|p| !cyclic.contains(p) && curve.add_points(p, p) == RationalPoint::Infinity)
        .expect("noncyclic rational torsion has full 2-torsion");
    vec![other.clone(), generator.clone()]
}

pub(super) fn two_torsion_x(
    curve: &WeierstrassCurve,
    points: &[RationalPoint],
) -> Option<BigRational> {
    points.iter().find_map(|p| match p {
        RationalPoint::Affine { x, y }
            if (y * BigInt::from(2) + &curve.coefficients()[0] * x + &curve.coefficients()[2])
                .is_zero() =>
        {
            Some(x.clone())
        }
        _ => None,
    })
}
