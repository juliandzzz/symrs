use std::collections::HashSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::modular::Zp64;

use super::super::{CurveArithmeticLimits, RationalPoint, WeierstrassCurve, reduce_integer};
use crate::Result;

pub(super) fn saturate(
    curve: &WeierstrassCurve,
    basis: &mut [RationalPoint],
    torsion: &[RationalPoint],
    candidates: &[RationalPoint],
    primes: u32,
) -> Result<Vec<u32>> {
    let mut checked = Vec::new();
    for p in (2..=primes).filter(|&p| Zp64::new(u64::from(p)).is_some()) {
        if basis.is_empty() {
            checked.push(p);
            continue;
        }
        let Some(count) = (p as usize)
            .checked_pow(basis.len() as u32)
            .filter(|&n| n <= 16_384)
        else {
            break;
        };
        loop {
            let survivors = kernel(curve, basis, torsion, p, count);
            if survivors.is_empty() {
                checked.push(p);
                break;
            }
            if !divide(curve, basis, torsion, candidates, p, &survivors)? {
                break;
            }
        }
    }
    Ok(checked)
}

fn kernel(
    curve: &WeierstrassCurve,
    basis: &[RationalPoint],
    torsion: &[RationalPoint],
    p: u32,
    count: usize,
) -> Vec<Vec<u32>> {
    let digits = |mut index| {
        (0..basis.len())
            .map(|_| {
                let digit = (index % p as usize) as u32;
                index /= p as usize;
                digit
            })
            .collect::<Vec<_>>()
    };
    let mut survivors = (1..count).map(digits).collect::<Vec<_>>();
    for q in (3..=509_u64).filter(|q| *q != u64::from(p)) {
        let Some(field) = Zp64::new(q) else {
            continue;
        };
        if (curve.invariants().discriminant.numer() % q).is_zero() {
            continue;
        }
        let reduced = FiniteCurve::new(curve, field);
        let points = reduced.points();
        if !points.len().is_multiple_of(p as usize) {
            continue;
        }
        let image = points
            .into_iter()
            .map(|r| reduced.multiply(r, p))
            .collect::<HashSet<_>>();
        let t = torsion
            .iter()
            .map(|r| reduced.reduce(r))
            .filter(|&r| r.is_some())
            .collect::<HashSet<_>>();
        let image = image
            .into_iter()
            .flat_map(|r| std::iter::once(r).chain(t.iter().map(move |&s| reduced.add(r, s))))
            .collect::<HashSet<_>>();
        let table = basis
            .iter()
            .map(|r| {
                let r = reduced.reduce(r);
                (0..p).map(|k| reduced.multiply(r, k)).collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        survivors.retain(|vector| {
            image.contains(
                &vector
                    .iter()
                    .zip(&table)
                    .fold(None, |acc, (&k, row)| reduced.add(acc, row[k as usize])),
            )
        });
        if survivors.is_empty() {
            break;
        }
    }
    survivors
}

fn divide(
    curve: &WeierstrassCurve,
    basis: &mut [RationalPoint],
    torsion: &[RationalPoint],
    candidates: &[RationalPoint],
    p: u32,
    survivors: &[Vec<u32>],
) -> Result<bool> {
    // Normalize each projective residue vector so its first nonzero entry is 1.
    // Replacing that generator with a rational p-division point has index p.
    let mut targets = Vec::new();
    for vector in survivors {
        let index = vector.iter().position(|&k| k != 0).expect("nonzero vector");
        if vector[index] != 1 {
            continue;
        }
        let mut target = RationalPoint::Infinity;
        for (&scalar, point) in vector.iter().zip(basis.iter()) {
            let multiple = curve.multiply(
                point,
                &BigInt::from(scalar),
                CurveArithmeticLimits::default(),
            )?;
            target = curve.add_points(&target, &multiple);
        }
        targets.push((index, target));
    }
    for point in candidates {
        let multiple = curve.multiply(point, &BigInt::from(p), CurveArithmeticLimits::default())?;
        let negative = curve.negate_point(&multiple);
        for (index, target) in &targets {
            if torsion.contains(&curve.add_points(target, &negative)) {
                basis[*index] = point.clone();
                return Ok(true);
            }
            if torsion.contains(&curve.add_points(target, &multiple)) {
                basis[*index] = curve.negate_point(point);
                return Ok(true);
            }
        }
    }
    Ok(false)
}

#[derive(Clone, Copy)]
struct FiniteCurve {
    field: Zp64,
    a: [u64; 3],
    linear: [u64; 2],
}

type Point = Option<(u64, u64)>;

impl FiniteCurve {
    fn new(curve: &WeierstrassCurve, field: Zp64) -> Self {
        let [a1, a2, a3, a4, a6] = curve
            .coefficients()
            .each_ref()
            .map(|c| reduce_integer(field, c.numer()));
        let half = field.inv(2).expect("odd characteristic");
        let u = field.mul(a1, half);
        let v = field.mul(a3, half);
        let a = [
            field.add(a2, field.mul(u, u)),
            field.add(a4, field.mul(a1, v)),
            field.add(a6, field.mul(v, v)),
        ];
        Self {
            field,
            a,
            linear: [u, v],
        }
    }

    fn reduce(self, point: &RationalPoint) -> Point {
        let RationalPoint::Affine { x, y } = point else {
            return None;
        };
        let f = self.field;
        let reduce = |v: &BigRational| {
            f.inv(reduce_integer(f, v.denom()))
                .map(|i| f.mul(reduce_integer(f, v.numer()), i))
        };
        let x = reduce(x)?;
        let y = f.add(
            reduce(y).expect("integral x implies integral y"),
            f.add(f.mul(self.linear[0], x), self.linear[1]),
        );
        Some((x, y))
    }

    fn points(self) -> Vec<Point> {
        let f = self.field;
        let q = f.characteristic();
        let mut square = vec![None; q as usize];
        for y in 0..=(q - 1) / 2 {
            square[f.mul(y, y) as usize] = Some(y);
        }
        let mut result = vec![None];
        let [a, b, c] = self.a;
        for x in 0..q {
            let rhs = f.add(f.mul(f.add(f.mul(f.add(x, a), x), b), x), c);
            if let Some(y) = square[rhs as usize] {
                result.push(Some((x, y)));
                if y != 0 {
                    result.push(Some((x, f.neg(y))));
                }
            }
        }
        result
    }

    fn add(self, r: Point, s: Point) -> Point {
        let (Some((x, y)), Some((u, v))) = (r, s) else {
            return r.or(s);
        };
        let f = self.field;
        let slope = if x == u {
            if f.add(y, v) == 0 {
                return None;
            }
            let derivative = f.add(
                f.mul(
                    x,
                    f.add(
                        f.mul(3 % f.characteristic(), x),
                        f.add(self.a[0], self.a[0]),
                    ),
                ),
                self.a[1],
            );
            f.mul(
                derivative,
                f.inv(f.add(y, y)).expect("not a vertical tangent"),
            )
        } else {
            f.mul(f.sub(v, y), f.inv(f.sub(u, x)).expect("distinct abscissae"))
        };
        let x_new = f.sub(f.mul(slope, slope), f.add(self.a[0], f.add(x, u)));
        Some((x_new, f.sub(f.mul(slope, f.sub(x, x_new)), y)))
    }

    fn multiply(self, mut r: Point, mut n: u32) -> Point {
        let mut result = None;
        while n > 0 {
            if n % 2 == 1 {
                result = self.add(result, r);
            }
            n /= 2;
            if n > 0 {
                r = self.add(r, r);
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn divides_a_rational_index_factor_and_certifies_saturation() {
        let curve = WeierstrassCurve::from_integers([0, 0, 1, -1, 0]).unwrap();
        let generator = RationalPoint::Affine {
            x: BigRational::from_integer(0.into()),
            y: BigRational::from_integer(0.into()),
        };
        let twice = curve.add(&generator, &generator).unwrap();
        let torsion = [RationalPoint::Infinity];
        let mut basis = [twice.clone()];
        assert!(
            saturate(&curve, &mut basis, &torsion, &[], 2)
                .unwrap()
                .is_empty()
        );
        assert_eq!(basis, [twice]);
        assert_eq!(
            saturate(
                &curve,
                &mut basis,
                &torsion,
                std::slice::from_ref(&generator),
                2
            )
            .unwrap(),
            [2]
        );
        assert_eq!(basis, [generator]);
    }
}
