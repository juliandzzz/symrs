//! Certify local saturation of a rational subgroup by good reduction.

use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::linear::{
    DenseMatrix,
    dense_modular::nullspace_mod_p_residues,
    online_basis::{OnlineBasis, PivotDirection},
};
use symrs_algebra::modular::Zp64;
use symrs_core::check_cancelled;

use super::super::{CurveArithmeticLimits, RationalPoint, WeierstrassCurve, reduce_integer};
use crate::{AntError, Result};

pub(super) fn saturate(
    curve: &WeierstrassCurve,
    basis: &mut [RationalPoint],
    torsion: &[RationalPoint],
    candidates: &[RationalPoint],
    primes: u32,
) -> Result<Vec<u32>> {
    let mut checked = Vec::new();
    for p in 2..=primes {
        check_cancelled()?;
        let Some(field) = Zp64::new(u64::from(p)) else {
            continue;
        };
        loop {
            let relations = kernel(curve, basis, torsion, field)?;
            if relations.is_empty() {
                checked.push(p);
                break;
            }
            // A nonzero local kernel does not prove rational divisibility.
            // If no lift is witnessed, leave this prime uncertified.
            if candidates.is_empty()
                || !divide(curve, basis, torsion, candidates, field, &relations)?
            {
                break;
            }
        }
    }
    Ok(checked)
}

/// Independent rows of the local tests cut out a subspace of F_p^rank.
/// Full column rank certifies saturation without forming any candidate vectors.
fn kernel(
    curve: &WeierstrassCurve,
    basis: &[RationalPoint],
    torsion: &[RationalPoint],
    field: Zp64,
) -> Result<Vec<Vec<u64>>> {
    if basis.is_empty() {
        return Ok(Vec::new());
    }
    let mut rows = OnlineBasis::rank_only(field, PivotDirection::Ascending);
    let discriminant = &curve.invariants().discriminant;
    for q in (3..=509_u64).step_by(2) {
        check_cancelled()?;
        let Some(local) = Zp64::new(q) else {
            continue;
        };
        if q == field.characteristic() || (discriminant.numer() % q).is_zero() {
            continue;
        }
        let reduced = FiniteCurve::new(curve, local);
        for row in reduced.local_tests(basis, torsion, field)? {
            rows.insert(row)?;
            if rows.rank() == basis.len() {
                return Ok(Vec::new());
            }
        }
    }
    let matrix = DenseMatrix::from_fn(rows.rank(), basis.len(), |i, j| {
        let (_, row) = rows.pivot(i).expect("index within rank");
        row.get(&j).copied().unwrap_or_default()
    })
    .map_err(|_| AntError::ResourceLimit("saturation matrix"))?;
    Ok(nullspace_mod_p_residues(&matrix, field)?)
}

fn divide(
    curve: &WeierstrassCurve,
    basis: &mut [RationalPoint],
    torsion: &[RationalPoint],
    candidates: &[RationalPoint],
    field: Zp64,
    relations: &[Vec<u64>],
) -> Result<bool> {
    let mut targets = HashMap::new();
    let limits = CurveArithmeticLimits::default().with_max_coordinate_bits(u64::MAX);
    for vector in relations {
        check_cancelled()?;
        let index = vector
            .iter()
            .position(|&k| k != 0)
            .expect("kernel basis vector");
        // A unit coefficient over Z, not merely mod p, ensures that
        // replacing this generator enlarges the rational span by index p.
        let scale = field.inv(vector[index]).expect("nonzero pivot");
        let mut target = RationalPoint::Infinity;
        for (&scalar, point) in vector.iter().zip(basis.iter()).filter(|(k, _)| **k != 0) {
            check_cancelled()?;
            let multiple =
                curve.multiply(point, &BigInt::from(field.mul(scale, scalar)), limits)?;
            target = curve.add_points(&target, &multiple);
        }
        for t in torsion {
            targets.insert(curve.add_points(&target, t), index);
        }
    }
    for point in candidates {
        check_cancelled()?;
        let multiple = curve.multiply(point, &BigInt::from(field.characteristic()), limits)?;
        if let Some(&index) = targets.get(&multiple) {
            basis[index] = point.clone();
            return Ok(true);
        }
        if let Some(&index) = targets.get(&curve.negate_point(&multiple)) {
            basis[index] = curve.negate_point(point);
            return Ok(true);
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

    /// Label the small good-reduction table modulo pE + torsion. Each new
    /// direction partitions the table into p translates of the previous span.
    /// The quotient has dimension at most two, regardless of rational rank.
    fn local_tests(
        self,
        basis: &[RationalPoint],
        torsion: &[RationalPoint],
        field: Zp64,
    ) -> Result<Vec<BTreeMap<usize, u64>>> {
        let points = self.points();
        let p = u32::try_from(field.characteristic()).expect("u32 saturation prime");
        if !points.len().is_multiple_of(p as usize) {
            return Ok(Vec::new());
        }
        let mut labels = HashMap::new();
        let torsion: Vec<_> = torsion.iter().map(|t| self.reduce(t)).collect();
        for point in points {
            check_cancelled()?;
            let multiple = self.multiply(point, p);
            for &t in &torsion {
                labels.insert(self.add(multiple, t), [0_u64; 2]);
            }
        }
        let mut rows = Vec::new();
        for (i, point) in basis.iter().enumerate() {
            check_cancelled()?;
            let r = self.reduce(point);
            if !labels.contains_key(&r) {
                let dimension = rows.len();
                let span: Vec<_> = labels.iter().map(|(&s, &v)| (s, v)).collect();
                let mut shift = None;
                for k in 1..p {
                    shift = self.add(shift, r);
                    for &(s, mut v) in &span {
                        v[dimension] = u64::from(k);
                        labels.insert(self.add(s, shift), v);
                    }
                }
                rows.push(BTreeMap::new());
            }
            for (row, value) in rows.iter_mut().zip(labels[&r]) {
                if value != 0 {
                    row.insert(i, value);
                }
            }
        }
        Ok(rows)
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
    fn local_kernel_scales_with_rank_not_the_number_of_residue_vectors() {
        let curve = WeierstrassCurve::from_integers([0, 0, 1, -1, 0]).unwrap();
        let point = RationalPoint::Affine {
            x: BigRational::zero(),
            y: BigRational::zero(),
        };
        let torsion = [RationalPoint::Infinity];
        for (rank, p) in [(8, 5), (16, 3), (32, 2)] {
            let field = Zp64::new(p).unwrap();
            let relations = kernel(&curve, &vec![point.clone(); rank], &torsion, field).unwrap();
            assert_eq!(relations.len(), rank - 1);
            for relation in relations {
                assert_eq!(relation.into_iter().sum::<u64>() % p, 0);
            }
        }
    }

    #[test]
    fn reductions_quotient_out_rational_torsion() {
        let curve = WeierstrassCurve::from_integers([0, 0, 0, -1, 0]).unwrap();
        let torsion: Vec<_> = std::iter::once(RationalPoint::Infinity)
            .chain((-1..=1).map(|x| RationalPoint::Affine {
                x: BigRational::from_integer(x.into()),
                y: BigRational::zero(),
            }))
            .collect();
        let basis = &torsion[1..3];
        let field = Zp64::new(2).unwrap();
        assert!(
            kernel(&curve, basis, &torsion[..1], field)
                .unwrap()
                .is_empty()
        );
        assert_eq!(kernel(&curve, basis, &torsion, field).unwrap().len(), 2);
    }

    #[test]
    fn reduction_recognizes_mixed_relations() {
        let curve = WeierstrassCurve::from_integers([0, 1, 1, -2, 0]).unwrap();
        let point = |x: i32| RationalPoint::Affine {
            x: BigRational::from_integer(x.into()),
            y: BigRational::zero(),
        };
        let a = point(0);
        let b = point(1);
        let torsion = [RationalPoint::Infinity];
        for p in [2_u32, 3, 5] {
            let multiple = curve
                .multiply(&b, &BigInt::from(p), CurveArithmeticLimits::default())
                .unwrap();
            let mut basis = [
                curve.add_points(&multiple, &curve.negate_point(&a)),
                a.clone(),
            ];
            let checked =
                saturate(&curve, &mut basis, &torsion, std::slice::from_ref(&b), p).unwrap();
            assert!(checked.contains(&p));
            assert_eq!(basis, [b.clone(), a.clone()]);
        }
    }

    #[test]
    fn cancelled_saturation_does_not_certify_primes() {
        let curve = WeierstrassCurve::from_integers([0, 0, 1, -1, 0]).unwrap();
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            saturate(&curve, &mut [], &[RationalPoint::Infinity], &[], 2)
        });
        assert_eq!(
            result,
            Err(AntError::Cancelled(symrs_core::Cancelled::timeout()))
        );
    }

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
