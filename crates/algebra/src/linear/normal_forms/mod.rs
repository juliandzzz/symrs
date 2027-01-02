//! Exact integer and polynomial normal forms (HNF, SNF, Frobenius) and PID module decomposition.
//!
//! Exact forms return unimodular or similarity transforms over the input ring.
//! The separate [`numeric_decompositions`] module provides symbolic 2×2 formulas
//! and floating-point decompositions with measured tolerance checks.

pub mod dixon;
mod frobenius;
mod integer;
mod limits;

pub mod numeric_decompositions;
mod pid_module;
mod polynomial;
mod reduction;
mod sparse;
pub mod wiedemann;

pub use super::dense_matrix::{DenseMatrix, MatrixShapeError};
pub use frobenius::{
    FrobeniusError, RationalCanonicalForm, rational_canonical_form,
    rational_canonical_form_with_limits,
};
pub use integer::{
    integer_column_hermite_form, integer_column_hermite_form_with_limits, integer_row_hermite_form,
    integer_row_hermite_form_with_limits, integer_smith_form, integer_smith_form_with_limits,
};
pub use limits::{NormalFormError, NormalFormLimits};
pub use pid_module::{
    FiniteAbelianGroupClassification, FiniteAbelianGroupError, PidModuleDecomposition,
    PrimaryCyclicDecomposition, classify_finite_abelian_group,
    classify_finite_abelian_group_with_limits, decompose_integer_module,
    decompose_integer_module_with_limits, decompose_polynomial_module,
    decompose_polynomial_module_with_limits,
};
pub use polynomial::{
    polynomial_hermite_form, polynomial_hermite_form_with_limits, polynomial_smith_form,
    polynomial_smith_form_with_limits,
};
pub use reduction::{HermiteForm, SmithForm};
pub use sparse::SparseIntegerMatrix;

#[cfg(test)]
mod tests {
    use std::ops::{AddAssign, Mul, SubAssign};

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Signed, Zero};

    use crate::rational::univariate::UniPolynomial;

    use super::*;

    #[test]
    fn integer_hermite_handles_pivot_insertion_residues_and_dependent_rows() {
        let a = integers([[0, -6, 9], [0, 0, 0], [4, 17, -8], [-8, -16, -11]]);
        let (h, u) = integer_row_hermite_form(&a).unwrap();
        assert_eq!(h, integers([[4, 5, 10], [0, 6, -9], [0, 0, 0], [0, 0, 0]]));
        assert_eq!(u.multiply(&a).unwrap(), h);
        assert!(determinant(&u, &BigInt::one()).abs().is_one());
        let (h_col, u_col) = integer_column_hermite_form(&a.transpose()).unwrap();
        assert_eq!(h_col, h.transpose());
        assert_eq!(a.transpose().multiply(&u_col).unwrap(), h_col);
        assert!(determinant(&u_col, &BigInt::one()).abs().is_one());
    }

    #[test]
    fn integer_smith_repairs_diagonal_divisibility_and_preserves_every_certificate() {
        let a = integers([[30, 0, 0, 0], [0, -12, 0, 0], [0, 0, 0, 0]]);
        let (s, u, v) = integer_smith_form(&a).unwrap();
        assert_eq!(s, integers([[6, 0, 0, 0], [0, 60, 0, 0], [0, 0, 0, 0]]));
        assert_eq!(u.multiply(&a).unwrap().multiply(&v).unwrap(), s);
        assert!(determinant(&u, &BigInt::one()).abs().is_one());
        assert!(determinant(&v, &BigInt::one()).abs().is_one());
    }

    #[test]
    fn integer_forms_preserve_invariants_above_machine_word_range() {
        let scale = BigInt::one() << 130_u32;
        let a =
            DenseMatrix::new(2, 2, [6, 2, 21, 17].map(|entry| entry * &scale).to_vec()).unwrap();
        let (h, u) = integer_row_hermite_form(&a).unwrap();
        assert_eq!(u.multiply(&a).unwrap(), h);
        assert_eq!(h.as_slice(), [3, 11, 0, 20].map(|entry| entry * &scale));
        let (s, u, v) = integer_smith_form(&a).unwrap();
        assert_eq!(u.multiply(&a).unwrap().multiply(&v).unwrap(), s);
        assert_eq!(s.as_slice(), [1, 0, 0, 60].map(|entry| entry * &scale));
        assert!(determinant(&u, &BigInt::one()).abs().is_one());
        assert!(determinant(&v, &BigInt::one()).abs().is_one());
    }

    #[test]
    fn integer_forms_agree_with_their_transform_and_canonical_conditions_on_small_inputs() {
        let mut random = 111_u64;
        for rows in 0..=4 {
            for cols in 0..=4 {
                for _ in 0..20 {
                    let a = DenseMatrix::from_fn(rows, cols, |_, _| {
                        BigInt::from(sample(&mut random) % 17) - 8
                    })
                    .unwrap();
                    let (h, u) = integer_row_hermite_form(&a).unwrap();
                    assert_integer_hermite(&h);
                    assert_eq!(u.multiply(&a).unwrap(), h);
                    assert_eq!(integer_row_hermite_form(&h).unwrap().0, h);
                    assert!(determinant(&u, &BigInt::one()).abs().is_one());
                    let (s, u, v) = integer_smith_form(&a).unwrap();
                    assert_integer_smith(&s);
                    assert_eq!(u.multiply(&a).unwrap().multiply(&v).unwrap(), s);
                    assert!(determinant(&u, &BigInt::one()).abs().is_one());
                    assert!(determinant(&v, &BigInt::one()).abs().is_one());
                }
            }
        }
    }

    #[test]
    fn hermite_keeps_dense_integer_reduction_within_a_moderate_bit_budget() {
        let mut random = 12_u64;
        let a = DenseMatrix::from_fn(24, 21, |_, _| {
            BigInt::from(sample(&mut random) % 4_093) - 2_046
        })
        .unwrap();
        let limits = NormalFormLimits::default().with_max_coefficient_bits(4_096);
        let (h, u) = integer_row_hermite_form_with_limits(&a, limits).unwrap();
        assert_integer_hermite(&h);
        assert_eq!(u.multiply(&a).unwrap(), h);
    }

    #[test]
    fn polynomial_forms_reduce_over_q_and_return_unimodular_transforms() {
        let x = poly(&[0, 1]);
        let xt = poly(&[1, 1]);
        let xf = poly(&[-1, 1]);
        let a = DenseMatrix::new(
            2,
            3,
            vec![
                &xt * &xf,
                x.clone(),
                UniPolynomial::zero(),
                UniPolynomial::zero(),
                &xt * &xt,
                UniPolynomial::zero(),
            ],
        )
        .unwrap();
        let (h, u) = polynomial_hermite_form(&a).unwrap();
        assert_eq!(h, a);
        assert_eq!(u.multiply(&a).unwrap(), h);
        assert_eq!(determinant(&u, &UniPolynomial::one()).degree(), Some(0));
        let (s, u, v) = polynomial_smith_form(&a).unwrap();
        assert_eq!(s[(0, 0)], UniPolynomial::one());
        assert_eq!(s[(1, 1)], (&xt * &xt) * (&xt * &xf));
        assert_eq!(u.multiply(&a).unwrap().multiply(&v).unwrap(), s);
        assert_eq!(determinant(&u, &UniPolynomial::one()).degree(), Some(0));
        assert_eq!(determinant(&v, &UniPolynomial::one()).degree(), Some(0));
    }

    #[test]
    fn polynomial_hermite_reduces_above_pivots_and_normalizes_rational_units() {
        let a = DenseMatrix::new(
            3,
            2,
            vec![
                poly(&[0, 0]),
                poly(&[-2, -2]),
                poly(&[0, 2]),
                poly(&[2, 2, 4]),
                poly(&[0, 0, -1]),
                poly(&[0, 1, 1, -2]),
            ],
        )
        .unwrap();
        let (h, u) = polynomial_hermite_form(&a).unwrap();
        assert_eq!(u.multiply(&a).unwrap(), h);
        assert_eq!(h[(0, 0)], poly(&[0, 1]));
        assert_eq!(h[(0, 1)], poly(&[2]));
        assert_eq!(h[(1, 1)], poly(&[1, 1]));
        for index in [(1, 0), (2, 0), (2, 1)] {
            assert!(h[index].is_zero());
        }
        assert_eq!(determinant(&u, &UniPolynomial::one()).degree(), Some(0));
    }

    #[test]
    fn polynomial_smith_produces_nonunit_gcd_and_lcm_in_divisibility_order() {
        let g = poly(&[1, 1]);
        let first = &g * &poly(&[-1, 1]);
        let second = &g * &g;
        let a = DenseMatrix::new(
            2,
            2,
            vec![first, UniPolynomial::zero(), UniPolynomial::zero(), second],
        )
        .unwrap();
        let (s, u, v) = polynomial_smith_form(&a).unwrap();
        assert_eq!(u.multiply(&a).unwrap().multiply(&v).unwrap(), s);
        assert_eq!(s[(0, 0)], g);
        assert_eq!(s[(1, 1)], poly(&[-1, -1, 1, 1]));
        assert!(s[(1, 1)].exact_quotient(&s[(0, 0)]).is_some());
        assert!(s[(0, 1)].is_zero() && s[(1, 0)].is_zero());
    }

    #[test]
    fn normal_forms_allow_large_coefficients_and_observe_cancellation() {
        let a = DenseMatrix::new(1, 1, vec![BigInt::one() << 65_536usize]).unwrap();
        assert_eq!(integer_smith_form(&a).unwrap().0, a);
        let limits = NormalFormLimits::unbounded().with_max_coefficient_bits(65_537);
        assert_eq!(
            integer_row_hermite_form_with_limits(&a, limits).unwrap().0,
            a
        );
        assert!(matches!(
            NormalFormLimits::unbounded().check_shape(usize::MAX, 2),
            Err(NormalFormError::Shape(_))
        ));
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert!(matches!(
                integer_smith_form(&a),
                Err(NormalFormError::Cancelled(_))
            ));
            assert!(matches!(
                integer_row_hermite_form(&a),
                Err(NormalFormError::Cancelled(_))
            ));
        });
    }

    #[test]
    fn shape_and_work_limits_reject_invalid_or_resource_exhausting_inputs() {
        assert!(matches!(
            DenseMatrix::new(2, 1, vec![0]),
            Err(MatrixShapeError::EntryCount { .. })
        ));
        assert!(matches!(
            DenseMatrix::<i32>::new(usize::MAX, 2, vec![]),
            Err(MatrixShapeError::SizeOverflow { .. })
        ));
        let tall = DenseMatrix::<i32>::new(usize::MAX, 0, vec![]).unwrap();
        let empty = DenseMatrix::new(0, 1, vec![]).unwrap();
        assert!(matches!(
            tall.multiply(&empty),
            Err(MatrixShapeError::SizeOverflow { .. })
        ));
        let a = integers([[2, -1], [1, 4]]);
        let limits = NormalFormLimits::default();
        assert_eq!(
            integer_row_hermite_form_with_limits(&a, limits.with_max_operations(0)),
            Err(NormalFormError::Operations { limit: 0 })
        );
        assert_eq!(
            integer_smith_form_with_limits(&a, limits.with_max_coefficient_bits(2)),
            Err(NormalFormError::CoefficientBits { limit: 2 })
        );
        let empty_relations = DenseMatrix::new(3, 0, vec![]).unwrap();
        assert_eq!(
            integer_smith_form_with_limits(&empty_relations, limits.with_max_matrix_entries(8)),
            Err(NormalFormError::MatrixEntries { limit: 8 })
        );
        let p = DenseMatrix::new(1, 1, vec![poly(&[0, 0, 1])]).unwrap();
        assert_eq!(
            polynomial_smith_form_with_limits(&p, limits.with_max_polynomial_degree(1)),
            Err(NormalFormError::PolynomialDegree { limit: 1 })
        );
    }

    fn integers<const ROWS: usize, const COLS: usize>(
        data: [[i32; COLS]; ROWS],
    ) -> DenseMatrix<BigInt> {
        DenseMatrix::new(
            ROWS,
            COLS,
            data.into_iter().flatten().map(BigInt::from).collect(),
        )
        .unwrap()
    }

    fn poly(coefficients: &[i32]) -> UniPolynomial {
        UniPolynomial::from_coefficients(
            coefficients
                .iter()
                .map(|&c| BigRational::from_integer(c.into())),
        )
    }

    fn assert_integer_hermite(h: &DenseMatrix<BigInt>) {
        let mut first_possible_pivot = 0;
        for row in 0..h.rows() {
            if let Some(col) = (0..h.cols()).find(|&col| !h[(row, col)].is_zero()) {
                assert!(col >= first_possible_pivot);
                assert!(h[(row, col)].is_positive());
                for up in 0..row {
                    assert!(!h[(up, col)].is_negative() && h[(up, col)] < h[(row, col)]);
                }
                first_possible_pivot = col + 1;
            } else {
                first_possible_pivot = h.cols();
            }
        }
    }

    fn assert_integer_smith(s: &DenseMatrix<BigInt>) {
        for row in 0..s.rows() {
            for col in 0..s.cols() {
                if row != col {
                    assert!(s[(row, col)].is_zero());
                }
            }
        }
        let mut previous = BigInt::one();
        for k in 0..s.rows().min(s.cols()) {
            let pivot = &s[(k, k)];
            if previous.is_zero() {
                assert!(pivot.is_zero());
            } else {
                assert!(!pivot.is_negative() && (pivot % &previous).is_zero());
            }
            previous = pivot.clone();
        }
    }

    fn determinant<T>(matrix: &DenseMatrix<T>, one: &T) -> T
    where
        T: Default + Clone + for<'a> AddAssign<&'a T> + for<'a> SubAssign<&'a T>,
        for<'a, 'b> &'a T: Mul<&'b T, Output = T>,
    {
        let n = matrix.rows();
        if n == 0 {
            return one.clone();
        }
        let mut result = T::default();
        for col in 0..n {
            let minor = DenseMatrix::from_fn(n - 1, n - 1, |r, c| {
                matrix[(r + 1, c + usize::from(c >= col))].clone()
            })
            .unwrap();
            let term = &matrix[(0, col)] * &determinant(&minor, one);
            if col % 2 == 0 {
                result += &term;
            } else {
                result -= &term;
            }
        }
        result
    }

    fn sample(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        *state >> 29
    }
}
