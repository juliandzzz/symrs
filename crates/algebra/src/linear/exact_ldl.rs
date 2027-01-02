//! Symmetric congruence elimination over exact fields. Non-square and
//! asymmetric inputs have neither an LDLᵀ certificate nor a Sylvester inertia.

use std::cmp::Ordering;
use std::mem;

use num_rational::BigRational;

use super::CheckedRational;
use super::exact_field::FieldError::{Arithmetic, NonUnit};
use super::exact_field::{
    CancelOnly, CanonicalField, FieldContext, FieldError, WorkMeter, checkpoint,
};
use super::normal_forms::DenseMatrix;
use crate::RationalField;

/// An exact order compatible with the field operations. An undecidable sign
/// must return an error, never `Equal`.
pub trait OrderedFieldContext<T>: FieldContext<T> {
    fn cmp_zero(&self, x: &T) -> Result<Ordering, Self::Error>;
}

impl OrderedFieldContext<BigRational> for BigRational {
    fn cmp_zero(&self, x: &BigRational) -> Result<Ordering, Self::Error> {
        Ok(x.cmp(&self.zero()))
    }
}

impl OrderedFieldContext<BigRational> for RationalField {
    fn cmp_zero(&self, x: &BigRational) -> Result<Ordering, Self::Error> {
        Ok(x.cmp(&self.zero()))
    }
}

impl OrderedFieldContext<BigRational> for CanonicalField<BigRational> {
    fn cmp_zero(&self, x: &BigRational) -> Result<Ordering, Self::Error> {
        Ok(x.cmp(&self.zero()))
    }
}

impl<E, F: FnMut(&BigRational) -> Result<(), E>> OrderedFieldContext<BigRational>
    for CheckedRational<F>
{
    fn cmp_zero(&self, x: &BigRational) -> Result<Ordering, E> {
        Ok(x.cmp(&self.zero()))
    }
}

/// Admissible diagonal entries in an LDLᵀ certificate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LdlMode {
    PositiveSemidefinite,
    PositiveDefinite,
}

/// A unit lower triangular matrix and the diagonal of D, in input order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Ldl<T> {
    pub lower: DenseMatrix<T>,
    pub diagonal: Vec<T>,
}

/// Dimensions of the positive, negative and null parts under congruence.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Inertia {
    pub positive: usize,
    pub negative: usize,
    pub zero: usize,
}

/// Leading determinants in increasing order, using one symmetric Schur pass.
/// No ordering on the field is needed. A nonsymmetric or nonsquare input, or
/// any zero leading minor, returns `None` rather than permuting axes.
pub fn leading_principal_minors<T: Clone, F: FieldContext<T>>(
    field: &F,
    a: &DenseMatrix<T>,
) -> Result<Option<Vec<T>>, FieldError<F::Error>> {
    let meter = &mut CancelOnly;
    checkpoint(meter, 1)?;
    let Some(mut a) = symmetric_upper(field, a, meter)? else {
        return Ok(None);
    };
    let mut support = Vec::new();
    let mut minors = Vec::with_capacity(a.rows());
    let mut product = field.one();
    for k in 0..a.rows() {
        checkpoint(meter, a.rows() - k)?;
        let pivot = &a[(k, k)];
        if field.try_is_zero(pivot).map_err(Arithmetic)? {
            return Ok(None);
        }
        product = field.mul(&product, pivot).map_err(Arithmetic)?;
        minors.push(product.clone());
        if k + 1 < a.rows() {
            schur_step(field, &mut a, k, &mut support, meter)?;
        }
    }
    Ok(Some(minors))
}

/// Factor `A = L D Lᵀ` without permutations. Returns `None` unless A is
/// symmetric and satisfies `mode`. A null pivot has a zero column below it.
pub fn factor_ldl<T: Clone, C: OrderedFieldContext<T>>(
    field: &C,
    a: &DenseMatrix<T>,
    mode: LdlMode,
) -> Result<Option<Ldl<T>>, FieldError<C::Error>> {
    factor_ldl_metered(field, a, mode, &mut CancelOnly)
}

/// Like [`factor_ldl`], charging validation, elimination and factor extraction.
pub fn factor_ldl_metered<T: Clone, C: OrderedFieldContext<T>>(
    field: &C,
    a: &DenseMatrix<T>,
    mode: LdlMode,
    meter: &mut impl WorkMeter,
) -> Result<Option<Ldl<T>>, FieldError<C::Error>> {
    let Some(mut lower) = eliminate(field, a, Goal::Factor(mode), |_, _, _, _| Ok(()), meter)?
    else {
        return Ok(None);
    };
    // The upper triangle holds normalized columns contiguously for streaming.
    let n = lower.rows();
    let mut diagonal = Vec::with_capacity(n);
    for k in 0..n {
        checkpoint(meter, n - k)?;
        diagonal.push(mem::replace(&mut lower[(k, k)], field.one()));
        for i in k + 1..n {
            lower[(i, k)] = mem::replace(&mut lower[(k, i)], field.zero());
        }
    }
    Ok(Some(Ldl { lower, diagonal }))
}

/// Stream each positive pivot as `(k, D[k], L[k+1.., k])`, in order,
/// without materializing the factors. Discard earlier records if the result
/// is `false` or an error: a later pivot can disprove definiteness.
pub fn record_ldl<T: Clone, C: OrderedFieldContext<T>>(
    field: &C,
    a: &DenseMatrix<T>,
    mode: LdlMode,
    mut record: impl FnMut(usize, &T, &[T]) -> Result<(), FieldError<C::Error>>,
) -> Result<bool, FieldError<C::Error>> {
    record_ldl_metered(
        field,
        a,
        mode,
        |k, d, tail, _| record(k, d, tail),
        &mut CancelOnly,
    )
}

/// Like [`record_ldl`], with the same work meter available to the recorder.
pub fn record_ldl_metered<T: Clone, C: OrderedFieldContext<T>, M: WorkMeter>(
    field: &C,
    a: &DenseMatrix<T>,
    mode: LdlMode,
    record: impl FnMut(usize, &T, &[T], &mut M) -> Result<(), FieldError<C::Error>>,
    meter: &mut M,
) -> Result<bool, FieldError<C::Error>> {
    Ok(eliminate(field, a, Goal::Factor(mode), record, meter)?.is_some())
}

/// Test exact symmetric positive semidefiniteness, allowing a null space.
pub fn is_positive_semidefinite<T: Clone, C: OrderedFieldContext<T>>(
    field: &C,
    a: &DenseMatrix<T>,
) -> Result<bool, FieldError<C::Error>> {
    is_positive_semidefinite_metered(field, a, &mut CancelOnly)
}

/// Metered version of [`is_positive_semidefinite`].
pub fn is_positive_semidefinite_metered<T: Clone, C: OrderedFieldContext<T>>(
    field: &C,
    a: &DenseMatrix<T>,
    meter: &mut impl WorkMeter,
) -> Result<bool, FieldError<C::Error>> {
    record_ldl_metered(
        field,
        a,
        LdlMode::PositiveSemidefinite,
        |_, _, _, _| Ok(()),
        meter,
    )
}

/// Test exact symmetric positive definiteness, rejecting any null pivot.
pub fn is_positive_definite<T: Clone, C: OrderedFieldContext<T>>(
    field: &C,
    a: &DenseMatrix<T>,
) -> Result<bool, FieldError<C::Error>> {
    is_positive_definite_metered(field, a, &mut CancelOnly)
}

/// Metered version of [`is_positive_definite`].
pub fn is_positive_definite_metered<T: Clone, C: OrderedFieldContext<T>>(
    field: &C,
    a: &DenseMatrix<T>,
    meter: &mut impl WorkMeter,
) -> Result<bool, FieldError<C::Error>> {
    record_ldl_metered(
        field,
        a,
        LdlMode::PositiveDefinite,
        |_, _, _, _| Ok(()),
        meter,
    )
}

/// Count signs using 1×1 and hyperbolic 2×2 pivots. Returns `None` only
/// for nonsquare or asymmetric input; singular forms retain their nullity.
pub fn sylvester_inertia<T: Clone, C: OrderedFieldContext<T>>(
    field: &C,
    a: &DenseMatrix<T>,
) -> Result<Option<Inertia>, FieldError<C::Error>> {
    sylvester_inertia_metered(field, a, &mut CancelOnly)
}

/// Metered version of [`sylvester_inertia`].
pub fn sylvester_inertia_metered<T: Clone, C: OrderedFieldContext<T>>(
    field: &C,
    a: &DenseMatrix<T>,
    meter: &mut impl WorkMeter,
) -> Result<Option<Inertia>, FieldError<C::Error>> {
    let mut inertia = Inertia::default();
    let reduced = eliminate(
        field,
        a,
        Goal::Count(&mut inertia),
        |_, _, _, _| Ok(()),
        meter,
    )?;
    Ok(reduced.map(|_| inertia))
}

/// Independently form `L D Lᵀ` by summing weighted outer products. Returns
/// `None` for incompatible dimensions, non-unit-lower L or a negative weight.
pub fn reconstruct_ldl<T: Clone, C: OrderedFieldContext<T>>(
    field: &C,
    factors: &Ldl<T>,
) -> Result<Option<DenseMatrix<T>>, FieldError<C::Error>> {
    reconstruct_ldl_metered(field, factors, &mut CancelOnly)
}

/// Metered version of [`reconstruct_ldl`]. Does not rerun elimination.
pub fn reconstruct_ldl_metered<T: Clone, C: OrderedFieldContext<T>>(
    field: &C,
    factors: &Ldl<T>,
    meter: &mut impl WorkMeter,
) -> Result<Option<DenseMatrix<T>>, FieldError<C::Error>> {
    checkpoint(meter, 1)?;
    let Ldl { lower, diagonal } = factors;
    let n = lower.rows();
    if n != lower.cols() || diagonal.len() != n {
        return Ok(None);
    }
    let mut entries = Vec::with_capacity(lower.as_slice().len());
    for k in 0..n {
        checkpoint(meter, n)?;
        let delta = field
            .sub(&lower[(k, k)], &field.one())
            .map_err(Arithmetic)?;
        if !field.try_is_zero(&delta).map_err(Arithmetic)? {
            return Ok(None);
        }
        for j in k + 1..n {
            if !field.try_is_zero(&lower[(k, j)]).map_err(Arithmetic)? {
                return Ok(None);
            }
        }
        entries.extend((0..n).map(|_| field.zero()));
    }
    let mut result = DenseMatrix::new(n, n, entries)?;
    let mut support = Vec::new();
    for (k, d) in diagonal.iter().enumerate() {
        checkpoint(meter, n - k)?;
        match field.cmp_zero(d).map_err(Arithmetic)? {
            Ordering::Less => return Ok(None),
            Ordering::Equal => continue,
            Ordering::Greater => {}
        }
        support.clear();
        for i in k..n {
            if !field.try_is_zero(&lower[(i, k)]).map_err(Arithmetic)? {
                support.push(i);
            }
        }
        for (pos, &i) in support.iter().enumerate() {
            checkpoint(meter, pos + 1)?;
            let scale = field.mul(d, &lower[(i, k)]).map_err(Arithmetic)?;
            for &j in &support[..=pos] {
                let term = field.mul(&scale, &lower[(j, k)]).map_err(Arithmetic)?;
                result[(i, j)] = field.add(&result[(i, j)], &term).map_err(Arithmetic)?;
            }
        }
    }
    for i in 1..n {
        checkpoint(meter, i)?;
        for j in 0..i {
            result[(j, i)] = result[(i, j)].clone();
        }
    }
    Ok(Some(result))
}

enum Goal<'a> {
    Factor(LdlMode),
    Count(&'a mut Inertia),
}

fn eliminate<T: Clone, C: OrderedFieldContext<T>, M: WorkMeter>(
    field: &C,
    input: &DenseMatrix<T>,
    mut goal: Goal<'_>,
    mut record: impl FnMut(usize, &T, &[T], &mut M) -> Result<(), FieldError<C::Error>>,
    meter: &mut M,
) -> Result<Option<DenseMatrix<T>>, FieldError<C::Error>> {
    checkpoint(meter, 1)?;
    let Some(mut a) = symmetric_upper(field, input, meter)? else {
        return Ok(None);
    };
    let n = a.rows();
    let mut support = Vec::new();
    let mut k = 0;
    while k < n {
        checkpoint(meter, n - k)?;
        let sign = field.cmp_zero(&a[(k, k)]).map_err(Arithmetic)?;
        match (&mut goal, sign) {
            (Goal::Factor(_), Ordering::Less)
            | (Goal::Factor(LdlMode::PositiveDefinite), Ordering::Equal) => return Ok(None),
            (Goal::Count(count), Ordering::Less) => count.negative += 1,
            (Goal::Count(count), Ordering::Greater) => count.positive += 1,
            _ => {}
        }
        if sign == Ordering::Equal {
            let mut partner = None;
            for i in k + 1..n {
                if !field.try_is_zero(&a[(k, i)]).map_err(Arithmetic)? {
                    partner = Some(i);
                    break;
                }
            }
            if let Some(partner) = partner {
                // A zero pivot coupled to any remaining axis has a negative 2×2 minor.
                let Goal::Count(count) = &mut goal else {
                    return Ok(None);
                };
                hyperbolic_step(field, &mut a, k, partner, meter)?;
                count.positive += 1;
                count.negative += 1;
                k += 2;
            } else {
                if let Goal::Count(count) = &mut goal {
                    count.zero += 1;
                }
                k += 1;
            }
            continue;
        }
        schur_step(field, &mut a, k, &mut support, meter)?;
        if matches!(goal, Goal::Factor(_)) {
            let tail = &a.as_slice()[k * n + k + 1..(k + 1) * n];
            record(k, &a[(k, k)], tail, meter)?;
        }
        k += 1;
    }
    Ok(Some(a))
}

fn schur_step<T, C: FieldContext<T>>(
    field: &C,
    a: &mut DenseMatrix<T>,
    k: usize,
    support: &mut Vec<usize>,
    meter: &mut impl WorkMeter,
) -> Result<(), FieldError<C::Error>> {
    support.clear();
    for i in k + 1..a.rows() {
        if !field.try_is_zero(&a[(k, i)]).map_err(Arithmetic)? {
            support.push(i);
        }
    }
    let inverse = field
        .try_inverse(&a[(k, k)])
        .map_err(Arithmetic)?
        .ok_or(NonUnit)?;
    // Consume unscaled entries left to right, then store L[i,k] over A[k,i].
    for (pos, &i) in support.iter().enumerate() {
        checkpoint(meter, support.len() - pos)?;
        let scale = field.mul(&a[(k, i)], &inverse).map_err(Arithmetic)?;
        subtract_row(field, a, i, k, &scale, &support[pos..])?;
        a[(k, i)] = scale;
    }
    Ok(())
}

fn symmetric_upper<T: Clone, C: FieldContext<T>>(
    field: &C,
    input: &DenseMatrix<T>,
    meter: &mut impl WorkMeter,
) -> Result<Option<DenseMatrix<T>>, FieldError<C::Error>> {
    let n = input.rows();
    if n != input.cols() {
        return Ok(None);
    }
    let mut entries = Vec::with_capacity(input.as_slice().len());
    for i in 0..n {
        checkpoint(meter, n)?;
        for j in 0..i {
            let delta = field
                .sub(&input[(i, j)], &input[(j, i)])
                .map_err(Arithmetic)?;
            if !field.try_is_zero(&delta).map_err(Arithmetic)? {
                return Ok(None);
            }
            entries.push(field.zero());
        }
        entries.extend_from_slice(&input.as_slice()[i * n + i..(i + 1) * n]);
    }
    Ok(Some(DenseMatrix::new(n, n, entries)?))
}

fn hyperbolic_step<T: Clone, C: OrderedFieldContext<T>>(
    field: &C,
    a: &mut DenseMatrix<T>,
    k: usize,
    partner: usize,
    meter: &mut impl WorkMeter,
) -> Result<(), FieldError<C::Error>> {
    let n = a.rows();
    let p = k + 1;
    checkpoint(meter, n - k)?;
    if partner != p {
        // Simultaneously exchange the two axes in the active upper triangle.
        for j in k..n {
            if j != p && j != partner {
                let left = (p.min(j), p.max(j));
                let right = (partner.min(j), partner.max(j));
                let temp = a[left].clone();
                a[left] = mem::replace(&mut a[right], temp);
            }
        }
        let temp = a[(p, p)].clone();
        a[(p, p)] = mem::replace(&mut a[(partner, partner)], temp);
    }
    // Solve [[0,b],[b,c]] [x,y]ᵀ = [A[k,i],A[p,i]]ᵀ. Its determinant
    // is -b², so the block contributes one sign of each kind even when c ≠ 0.
    let inv_b = field
        .try_inverse(&a[(k, p)])
        .map_err(Arithmetic)?
        .ok_or(NonUnit)?;
    let mut support = Vec::new();
    for i in p + 1..n {
        if !field.try_is_zero(&a[(k, i)]).map_err(Arithmetic)?
            || !field.try_is_zero(&a[(p, i)]).map_err(Arithmetic)?
        {
            support.push(i);
        }
    }
    for (pos, &i) in support.iter().enumerate() {
        let columns = &support[pos..];
        checkpoint(meter, columns.len())?;
        let y = field.mul(&a[(k, i)], &inv_b).map_err(Arithmetic)?;
        let cy = field.mul(&a[(p, p)], &y).map_err(Arithmetic)?;
        let rhs = field.sub(&a[(p, i)], &cy).map_err(Arithmetic)?;
        let x = field.mul(&rhs, &inv_b).map_err(Arithmetic)?;
        subtract_row(field, a, i, k, &x, columns)?;
        checkpoint(meter, columns.len())?;
        subtract_row(field, a, i, p, &y, columns)?;
    }
    Ok(())
}

fn subtract_row<T, C: FieldContext<T>>(
    field: &C,
    a: &mut DenseMatrix<T>,
    row: usize,
    pivot: usize,
    scale: &T,
    columns: &[usize],
) -> Result<(), FieldError<C::Error>> {
    for &j in columns {
        let term = field.mul(scale, &a[(pivot, j)]).map_err(Arithmetic)?;
        a[(row, j)] = field.sub(&a[(row, j)], &term).map_err(Arithmetic)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use symrs_core::{CancellationToken, Cancelled, with_cancellation};

    use super::LdlMode::{PositiveDefinite, PositiveSemidefinite};
    use super::*;

    fn q(value: i32) -> BigRational {
        BigRational::from_integer(value.into())
    }

    fn matrix<const N: usize>(rows: [[i32; N]; N]) -> DenseMatrix<BigRational> {
        DenseMatrix::new(N, N, rows.into_iter().flatten().map(q).collect()).unwrap()
    }

    #[test]
    fn leading_minors_need_no_sign_or_permutation() {
        let a = matrix([[-2, 1, 0], [1, 1, 1], [0, 1, 2]]);
        assert_eq!(
            leading_principal_minors(&RationalField, &a).unwrap(),
            Some(vec![q(-2), q(-3), q(-4)])
        );
        for rejected in [
            matrix([[0, 1], [1, 1]]),
            matrix([[1, 1], [1, 1]]),
            matrix([[1, 0], [1, 1]]),
        ] {
            assert_eq!(
                leading_principal_minors(&RationalField, &rejected).unwrap(),
                None
            );
        }
    }

    #[test]
    fn positive_definite_has_exact_fractional_pivots() {
        let field = CanonicalField::<BigRational>::new();
        let a = matrix([[2, 1, -1], [1, 3, 0], [-1, 0, 4]]);
        let factors = factor_ldl(&field, &a, PositiveDefinite).unwrap().unwrap();
        assert_eq!(factors.diagonal, [q(2), q(5) / q(2), q(17) / q(5)]);
        assert_eq!(factors.lower[(1, 0)], q(1) / q(2));
        assert_eq!(factors.lower[(2, 0)], -q(1) / q(2));
        assert_eq!(factors.lower[(2, 1)], q(1) / q(5));
        assert!(is_positive_definite(&field, &a).unwrap());
        assert_eq!(reconstruct_ldl(&field, &factors).unwrap(), Some(a));
    }

    #[test]
    fn singular_psd_streams_only_positive_weights_and_normalized_columns() {
        let a = matrix([[4, 2, -2], [2, 1, -1], [-2, -1, 3]]);
        let mut terms = Vec::new();
        let valid = record_ldl(&RationalField, &a, PositiveSemidefinite, |k, d, tail| {
            terms.push((k, d.clone(), tail.to_vec()));
            Ok(())
        })
        .unwrap();
        assert!(valid);
        assert_eq!(
            terms,
            [
                (0, q(4), vec![q(1) / q(2), -q(1) / q(2)]),
                (2, q(2), vec![])
            ]
        );
        let factors = factor_ldl(&RationalField, &a, PositiveSemidefinite)
            .unwrap()
            .unwrap();
        assert_eq!(factors.diagonal, [q(4), q(0), q(2)]);
        assert_eq!(factors.lower[(2, 1)], q(0));
        assert_eq!(
            factor_ldl(&RationalField, &a, PositiveDefinite).unwrap(),
            None
        );
        assert!(!is_positive_definite(&RationalField, &a).unwrap());
        assert!(is_positive_semidefinite(&RationalField, &a).unwrap());
        assert_eq!(reconstruct_ldl(&RationalField, &factors).unwrap(), Some(a));
    }

    #[test]
    fn negative_or_coupled_null_schur_pivots_disprove_psd() {
        let negative = matrix([[1, 2], [2, 1]]);
        let coupled = matrix([[1, 1, 1], [1, 1, 2], [1, 2, 1]]);
        for a in [negative, coupled] {
            assert_eq!(
                factor_ldl(&RationalField, &a, PositiveSemidefinite).unwrap(),
                None
            );
            assert!(!is_positive_semidefinite(&RationalField, &a).unwrap());
            let counts = sylvester_inertia(&RationalField, &a).unwrap().unwrap();
            assert_eq!(
                counts,
                Inertia {
                    positive: a.rows() - 1,
                    negative: 1,
                    zero: 0
                }
            );
        }
    }

    #[test]
    fn inertia_swaps_nonadjacent_partner_and_updates_both_couplings() {
        // After the block [[0,2],[2,3]], the remaining Schur complement
        // is [[4,4],[4,4]]. Ignoring the second diagonal loses the nullity.
        let a = matrix([[0, 0, 2, 2], [0, 4, 2, 6], [2, 2, 3, 7], [2, 6, 7, 15]]);
        assert_eq!(
            sylvester_inertia(&RationalField, &a).unwrap(),
            Some(Inertia {
                positive: 2,
                negative: 1,
                zero: 1
            })
        );
        let lorentzian = matrix([[0, -2, 1, 0], [-2, 0, 0, 0], [1, 0, 2, 0], [0, 0, 0, 3]]);
        assert_eq!(
            sylvester_inertia(&RationalField, &lorentzian).unwrap(),
            Some(Inertia {
                positive: 3,
                negative: 1,
                zero: 0
            })
        );
    }

    #[test]
    fn independent_replay_rejects_malformed_certificates() {
        let mut candidate = Ldl {
            lower: matrix([[1, 0], [2, 1]]),
            diagonal: vec![q(2), q(0)],
        };
        assert_eq!(
            reconstruct_ldl(&RationalField, &candidate).unwrap(),
            Some(matrix([[2, 4], [4, 8]]))
        );
        candidate.diagonal[1] = q(-1);
        assert_eq!(reconstruct_ldl(&RationalField, &candidate).unwrap(), None);
        candidate.diagonal[1] = q(0);
        candidate.lower[(0, 1)] = q(1);
        assert_eq!(reconstruct_ldl(&RationalField, &candidate).unwrap(), None);
        candidate.lower = matrix([[1, 0], [2, 0]]);
        assert_eq!(reconstruct_ldl(&RationalField, &candidate).unwrap(), None);
        candidate.lower = matrix([[1]]);
        assert_eq!(reconstruct_ldl(&RationalField, &candidate).unwrap(), None);
    }

    #[test]
    fn symmetry_and_shape_checked_before_any_record() {
        for a in [
            matrix([[1, 0], [1, 1]]),
            DenseMatrix::new(0, 2, vec![]).unwrap(),
        ] {
            assert!(
                !record_ldl(
                    &RationalField,
                    &a,
                    PositiveSemidefinite,
                    |_, _, _| unreachable!()
                )
                .unwrap()
            );
            assert_eq!(sylvester_inertia(&RationalField, &a).unwrap(), None);
        }
        let empty = matrix::<0>([]);
        assert!(is_positive_definite(&q(0), &empty).unwrap());
        assert_eq!(
            sylvester_inertia(&RationalField, &empty).unwrap(),
            Some(Inertia::default())
        );
        let factors = factor_ldl(&RationalField, &empty, PositiveSemidefinite)
            .unwrap()
            .unwrap();
        assert_eq!(
            reconstruct_ldl(&RationalField, &factors).unwrap(),
            Some(empty)
        );
    }

    #[test]
    fn path_laplacian_factor_and_replay_work_grow_quadratically() {
        for n in [32, 128] {
            let a = DenseMatrix::from_fn(n, n, |i, j| {
                q(match i.abs_diff(j) {
                    0 if i == 0 || i + 1 == n => 1,
                    0 => 2,
                    1 => -1,
                    _ => 0,
                })
            })
            .unwrap();
            let mut work = 0usize;
            let mut meter = |units: usize| {
                work += units;
                Ok(())
            };
            let factors = factor_ldl_metered(&RationalField, &a, PositiveSemidefinite, &mut meter)
                .unwrap()
                .unwrap();
            assert_eq!(&factors.diagonal[..n - 1], vec![q(1); n - 1]);
            assert_eq!(factors.diagonal[n - 1], q(0));
            assert_eq!(
                reconstruct_ldl_metered(&RationalField, &factors, &mut meter).unwrap(),
                Some(a)
            );
            assert!((n * n..=6 * n * n).contains(&work));
        }
    }

    #[test]
    fn anti_diagonal_splits_into_hyperbolic_planes_and_a_null_axis() {
        let n = 129;
        let a = DenseMatrix::from_fn(n, n, |i, j| {
            q(if i + j == n - 1 && i != j { -3 } else { 0 })
        })
        .unwrap();
        assert_eq!(
            sylvester_inertia(&RationalField, &a).unwrap(),
            Some(Inertia {
                positive: 64,
                negative: 64,
                zero: 1
            })
        );
    }

    enum Obstruction {
        Zero,
        Sign,
        Inverse,
        NonUnit,
    }

    impl FieldContext<BigRational> for Obstruction {
        type Error = &'static str;

        fn zero(&self) -> BigRational {
            q(0)
        }
        fn one(&self) -> BigRational {
            q(1)
        }
        fn is_zero(&self, x: &BigRational) -> bool {
            RationalField.is_zero(x)
        }
        fn sub(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, Self::Error> {
            Ok(x - y)
        }
        fn mul(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, Self::Error> {
            Ok(x * y)
        }
        fn neg(&self, x: &BigRational) -> BigRational {
            -x
        }
        fn try_inv(&self, x: &BigRational) -> Option<BigRational> {
            RationalField.try_inv(x)
        }
        fn try_is_zero(&self, x: &BigRational) -> Result<bool, Self::Error> {
            if matches!(self, Self::Zero) {
                return Err("unknown zero");
            }
            Ok(self.is_zero(x))
        }
        fn try_inverse(&self, x: &BigRational) -> Result<Option<BigRational>, Self::Error> {
            match self {
                Self::Inverse => Err("unknown inverse"),
                Self::NonUnit => Ok(None),
                _ => Ok(self.try_inv(x)),
            }
        }
    }

    impl OrderedFieldContext<BigRational> for Obstruction {
        fn cmp_zero(&self, x: &BigRational) -> Result<Ordering, Self::Error> {
            if matches!(self, Self::Sign) {
                return Err("unknown sign");
            }
            Ok(x.cmp(&q(0)))
        }
    }

    #[test]
    fn unresolved_probes_and_proven_nonunits_remain_distinct() {
        let a = matrix([[0, 1], [1, 0]]);
        assert_eq!(
            is_positive_semidefinite(&Obstruction::Zero, &a),
            Err(Arithmetic("unknown zero"))
        );
        assert_eq!(
            sylvester_inertia(&Obstruction::Sign, &a),
            Err(Arithmetic("unknown sign"))
        );
        assert_eq!(
            sylvester_inertia(&Obstruction::Inverse, &a),
            Err(Arithmetic("unknown inverse"))
        );
        assert_eq!(sylvester_inertia(&Obstruction::NonUnit, &a), Err(NonUnit));
        let scalar = matrix([[1]]);
        assert_eq!(
            is_positive_definite(&Obstruction::Inverse, &scalar),
            Err(Arithmetic("unknown inverse"))
        );
        assert_eq!(
            is_positive_definite(&Obstruction::NonUnit, &scalar),
            Err(NonUnit)
        );
    }

    #[test]
    fn cancellation_and_recorder_errors_are_not_negative_answers() {
        let token = CancellationToken::new();
        token.cancel();
        let cancelled = FieldError::Cancelled(Cancelled::requested());
        let empty = matrix::<0>([]);
        assert_eq!(
            with_cancellation(&token, || is_positive_definite(&RationalField, &empty)),
            Err(cancelled.clone())
        );
        let a = matrix([[1, 0], [0, 2]]);
        let result = record_ldl_metered(
            &RationalField,
            &a,
            PositiveDefinite,
            |_, _, _, meter| {
                meter.charge(1000)?;
                Ok(())
            },
            &mut |units: usize| {
                if units >= 1000 {
                    Err(Cancelled::requested())
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(result, Err(cancelled));
        let mut work = 0usize;
        let mut limit = |units: usize| {
            work += units;
            if work > 5 {
                Err(Cancelled::timeout())
            } else {
                Ok(())
            }
        };
        let result = sylvester_inertia_metered(&RationalField, &a, &mut limit);
        assert_eq!(result, Err(FieldError::Cancelled(Cancelled::timeout())));
    }
}
