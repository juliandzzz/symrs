//! Differential and rank certificates checked independently of the local pencil.

use std::time::Duration;

use num_traits::Zero;
use symrs_algebra::{RationalFunction as R, RationalFunctionMatrix as Matrix, UniPolynomial};

use super::*;

#[test]
fn finite_shift_and_regular_denominator_retain_the_whole_rational_system() {
    let x = Symbol::new("x");
    let a = BigRational::new(3.into(), 2.into());
    let point = ReductionPoint::Finite(a.clone());
    let z = R::variable(x.clone()).sub(&R::from_rational(a)).unwrap();
    let unit = z.add(&R::one()).unwrap();
    let a12 = power(&z, -5).div(&unit).unwrap();
    let matrix = sparse(2, [(0, 1, a12)]);
    let result = moser_reduce(&matrix, &x, &point).unwrap();
    assert_eq!((result.initial_rank(), result.poincare_rank()), (4, 0));
    assert_eq!(
        result.gauge(),
        &sparse(2, [(0, 0, R::one()), (1, 1, power(&z, 4))])
    );
    assert_eq!(result.reduced()[(0, 1)], power(&z, -1).div(&unit).unwrap());
    assert_eq!(result.reduced()[(1, 1)], integer(-4).div(&z).unwrap());
    replay(&matrix, &x, &result);
}

#[test]
fn infinity_reverses_the_extra_logarithmic_derivative() {
    let x = Symbol::new("x");
    let t = R::variable(x.clone());
    let matrix = sparse(2, [(0, 1, power(&t, 3))]);
    let result = super_reduce(&matrix, &x, &ReductionPoint::Infinity).unwrap();
    assert_eq!((result.initial_rank(), result.poincare_rank()), (4, 0));
    assert_eq!(result.gauge()[(1, 1)], power(&t, -4));
    assert_eq!(result.reduced()[(0, 1)], power(&t, -1));
    assert_eq!(result.reduced()[(1, 1)], integer(4).div(&t).unwrap());
    replay(&matrix, &x, &result);
}

#[test]
fn nilpotent_leading_term_does_not_imply_moser_reducibility() {
    let x = Symbol::new("x");
    let t = R::variable(x.clone());
    let matrix = sparse(2, [(0, 1, power(&t, -2)), (1, 0, power(&t, -1))]);
    // The rank-one leading term squares to zero, but det of the pencil is -1.
    let result = moser_reduce(&matrix, &x, &origin()).unwrap();
    assert_eq!((result.poincare_rank(), result.leading_rank()), (1, 1));
    assert_eq!(result.steps(), 0);
    assert_eq!(result.reduced(), &matrix);
    assert_eq!(result.gauge(), &Matrix::identity(2).unwrap());
}

#[test]
fn repeated_reduction_in_a_nondiagonal_basis() {
    let x = Symbol::new("x");
    let u = power(&R::variable(x.clone()), -20);
    let matrix =
        Matrix::from_rows(vec![vec![u.clone(), u.neg()], vec![u.clone(), u.neg()]]).unwrap();
    let result = moser_reduce(&matrix, &x, &origin()).unwrap();
    assert_eq!(
        (result.initial_rank(), result.initial_leading_rank()),
        (19, 1)
    );
    assert_eq!(result.poincare_rank(), 0);
    assert!(result.steps() >= 19);
    replay(&matrix, &x, &result);
}

#[test]
fn super_reduction_removes_subordinate_poles_after_moser_stops() {
    let x = Symbol::new("x");
    let t = R::variable(x.clone());
    let matrix = sparse(3, [(0, 0, power(&t, -5)), (1, 2, power(&t, -3))]);
    let moser = moser_reduce(&matrix, &x, &origin()).unwrap();
    assert_eq!(moser.steps(), 0);
    let result = super_reduce(&matrix, &x, &origin()).unwrap();
    assert_eq!((result.poincare_rank(), result.leading_rank()), (4, 1));
    assert_eq!(result.reduced()[(1, 2)], power(&t, -1));
    assert_eq!(result.reduced()[(2, 2)], integer(-2).div(&t).unwrap());
    assert_eq!(
        super_reduce(result.reduced(), &x, &origin())
            .unwrap()
            .steps(),
        0
    );
    replay(&matrix, &x, &result);
}

#[test]
fn unequal_height_columns_cancel_by_a_polynomial_lift() {
    let x = Symbol::new("x");
    let t = R::variable(x.clone());
    let matrix = sparse(2, [(0, 0, power(&t, -5)), (0, 1, power(&t, -3))]);
    let result = super_reduce(&matrix, &x, &origin()).unwrap();
    assert_eq!(result.gauge()[(0, 1)], power(&t, 2).neg());
    assert_eq!(result.reduced()[(0, 1)], integer(2).mul(&t).unwrap());
    replay(&matrix, &x, &result);
}

#[test]
fn a_long_singular_chain_needs_a_lift_before_shearing() {
    let x = Symbol::new("x");
    let t = R::variable(x.clone());
    let matrix = sparse(
        4,
        [
            (3, 0, power(&t, -2)),
            (3, 1, power(&t, -1)),
            (1, 2, power(&t, -1)),
            (2, 3, power(&t, -1)),
        ],
    );
    let result = super_reduce(&matrix, &x, &origin()).unwrap();
    assert_eq!(result.poincare_rank(), 0);
    assert_eq!(result.gauge()[(0, 1)], t.neg());
    replay(&matrix, &x, &result);
}

#[test]
fn leading_rank_can_drop_while_poincare_rank_stays_fixed() {
    let x = Symbol::new("x");
    let u = power(&R::variable(x.clone()), -2);
    let matrix = sparse(3, [(0, 0, u.clone()), (1, 2, u)]);
    let result = moser_reduce(&matrix, &x, &origin()).unwrap();
    assert_eq!((result.initial_rank(), result.poincare_rank()), (1, 1));
    assert_eq!(
        (result.initial_leading_rank(), result.leading_rank()),
        (2, 1)
    );
    assert_eq!(
        result.initial_measure(),
        BigRational::new(5.into(), 3.into())
    );
    assert_eq!(result.measure(), BigRational::new(4.into(), 3.into()));
    assert_eq!(
        result.measure(),
        moser_rank(result.reduced(), &x, &origin())
            .unwrap()
            .measure()
    );
    replay(&matrix, &x, &result);
}

#[test]
fn the_invariant_low_subspace_need_not_be_a_coordinate_axis() {
    let x = Symbol::new("x");
    let t = R::variable(x.clone());
    let matrix = sparse(
        3,
        [
            (1, 0, power(&t, -2)),
            (2, 0, power(&t, -2).neg()),
            (0, 1, power(&t, -1)),
            (0, 2, power(&t, -1)),
        ],
    );
    let result = super_reduce(&matrix, &x, &origin()).unwrap();
    assert_eq!(result.poincare_rank(), 0);
    replay(&matrix, &x, &result);
}

#[test]
fn ordinary_and_fuchsian_inputs_require_no_shear() {
    let x = Symbol::new("x");
    let t = R::variable(x.clone());
    for (entry, rank) in [(t.clone(), 0), (power(&t, -1), 1)] {
        let matrix = sparse(2, [(0, 1, entry)]);
        assert_eq!(
            moser_rank(&matrix, &x, &origin()).unwrap(),
            MoserRank {
                poincare_rank: 0,
                dimension: NonZeroUsize::new(2).unwrap(),
                leading_rank: rank
            }
        );
        let result = super_reduce(&matrix, &x, &origin()).unwrap();
        assert_eq!(result.steps(), 0);
        assert_eq!(result.reduced(), &matrix);
    }
}

#[test]
fn rejects_invalid_data_cancellation_and_false_certificates() {
    let x = Symbol::new("x");
    for matrix in [Matrix::zeros(0, 0).unwrap(), Matrix::zeros(1, 2).unwrap()] {
        assert_eq!(
            super_reduce(&matrix, &x, &origin()),
            Err(ReductionError::InvalidDimensions)
        );
    }
    let foreign = sparse(1, [(0, 0, R::variable(Symbol::new("y")))]);
    assert_eq!(
        moser_reduce(&foreign, &x, &origin()),
        Err(ReductionError::ForeignVariable)
    );
    let invalid = ReductionPoint::Finite(BigRational::new_raw(1.into(), 0.into()));
    let matrix = Matrix::identity(1).unwrap();
    assert_eq!(
        moser_rank(&matrix, &x, &invalid),
        Err(ReductionError::InvalidPoint)
    );
    let stopped = symrs_core::with_timeout(Duration::ZERO, || super_reduce(&matrix, &x, &origin()));
    assert!(matches!(stopped, Err(ReductionError::Cancelled(_))));
    let mut result = super_reduce(&matrix, &x, &origin()).unwrap();
    let zero = Matrix::zeros(1, 1).unwrap();
    assert!(!result.verify(&zero, &x).unwrap());
    result.gauge = zero;
    assert!(!result.verify(&matrix, &x).unwrap());
}

fn origin() -> ReductionPoint {
    ReductionPoint::Finite(BigRational::zero())
}

fn integer(value: i32) -> R {
    R::from_rational(BigRational::from_integer(value.into()))
}

fn power(x: &R, exponent: i32) -> R {
    let value = x.pow(exponent.unsigned_abs()).unwrap();
    if exponent < 0 {
        value.reciprocal().unwrap()
    } else {
        value
    }
}

fn sparse<const N: usize>(size: usize, terms: [(usize, usize, R); N]) -> Matrix {
    let mut entries = vec![R::zero(); size * size];
    for (row, column, value) in terms {
        entries[row * size + column] = value;
    }
    Matrix::new(size, size, entries).unwrap()
}

// Independent quotient-rule differentiation and entrywise matrix products.
fn replay(matrix: &Matrix, variable: &Symbol, result: &MoserReduction) {
    let gauge = result.gauge();
    assert_eq!(gauge.rank().unwrap(), matrix.rows());
    let polynomial = |p| UniPolynomial::from_polynomial(p, variable, usize::MAX).unwrap();
    for i in 0..matrix.rows() {
        for j in 0..matrix.columns() {
            let entry = &gauge[(i, j)];
            let a = polynomial(entry.numerator());
            let b = polynomial(entry.denominator());
            let numerator = a.derivative().mul(&b).sub(&a.mul(&b.derivative()));
            let derivative = numerator
                .to_rational_function(&b.mul(&b), variable)
                .unwrap();
            let mut residual = derivative.neg();
            for l in 0..matrix.rows() {
                residual = residual
                    .add(&matrix[(i, l)].mul(&gauge[(l, j)]).unwrap())
                    .unwrap();
                residual = residual
                    .sub(&gauge[(i, l)].mul(&result.reduced()[(l, j)]).unwrap())
                    .unwrap();
            }
            assert!(residual.is_zero(), "residual[{i},{j}] = {residual}");
        }
    }
}
