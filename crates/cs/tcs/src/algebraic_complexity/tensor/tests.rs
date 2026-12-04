use super::*;

#[test]
fn verifies_strassens_seven_term_decomposition() {
    let terms = strassen_2x2();
    assert_eq!(terms.len(), 7);
    assert_eq!(
        verify_brent(square(2), &terms, &TcsLimits::default()),
        Ok(vec![])
    );
}

#[test]
fn verifies_block_composition_and_locates_missing_terms_residuals() {
    let shape = square(4);
    let limits = TcsLimits::default();
    let terms = strassen_4x4();
    assert_eq!(terms.len(), 49);
    assert_eq!(verify_brent(shape, &terms, &limits), Ok(vec![]));

    // The omitted product uses the trace of each input and contributes to the diagonal.
    let mut expected = Vec::new();
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                expected.push(BrentResidual {
                    left: [a, a],
                    right: [b, b],
                    output: [c, c],
                    difference: q(-1, 1),
                });
            }
        }
    }
    for threads in [1, 2] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert_eq!(
            pool.install(|| verify_brent(shape, &terms[1..], &limits))
                .unwrap(),
            expected
        );
    }
}

#[test]
fn verifies_rectangular_row_major_indices_and_reports_missing_and_spurious_coefficients() {
    let shape = MatrixMultiplicationShape {
        rows: 2,
        inner: 3,
        cols: 2,
    };
    let limits = TcsLimits::default();
    let mut terms = Vec::new();
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..2 {
                terms.push(FactorTriple::new(
                    basis(6, i * 3 + j),
                    basis(6, j * 2 + k),
                    basis(4, i * 2 + k),
                ));
            }
        }
    }
    assert_eq!(verify_brent(shape, &terms, &limits), Ok(vec![]));

    // Substitute B[2,0] for B[1,1] in the term A[0,1] * B[1,1] -> C[0,1].
    terms[3] = FactorTriple::new(basis(6, 1), basis(6, 4), basis(4, 1));
    assert_eq!(
        verify_brent(shape, &terms, &limits),
        Ok(vec![
            BrentResidual {
                left: [0, 1],
                right: [1, 1],
                output: [0, 1],
                difference: q(-1, 1)
            },
            BrentResidual {
                left: [0, 1],
                right: [2, 0],
                output: [0, 1],
                difference: q(1, 1)
            },
        ])
    );
}

#[test]
fn sums_rational_products_exactly_and_accepts_noncanonical_ratios() {
    let raw = BigRational::new_raw(6.into(), (-8).into());
    let mut terms = [
        scalar(raw, q(2, 3), q(-1, 1)),
        scalar(q(5, 7), q(7, 2), q(1, 5)),
    ];
    let limits = TcsLimits::default();
    assert_eq!(verify_brent(square(1), &terms, &limits), Ok(vec![]));

    // Changing the second product from 1/2 to 5/14 changes the sum from 1 to 6/7.
    terms[1] = scalar(q(5, 7), q(7, 2), q(1, 7));
    assert_eq!(
        verify_brent(square(1), &terms, &limits),
        Ok(vec![BrentResidual {
            left: [0, 0],
            right: [0, 0],
            output: [0, 0],
            difference: q(-1, 7)
        }])
    );
}

#[test]
fn rejects_nonpositive_shapes_ragged_factors_and_raw_zero_denominators() {
    let limits = TcsLimits::default();
    let ragged = FactorTriple::new(vec![q(1, 1)], vec![], vec![q(1, 1)]);
    let invalid = scalar(q(0, 1), q(1, 1), BigRational::new_raw(0.into(), 0.into()));
    for result in [
        verify_brent(square(0), &[], &limits),
        verify_brent(square(1), &[ragged], &limits),
        verify_brent(square(1), &[invalid], &limits),
    ] {
        assert!(matches!(result, Err(TcsError::InvalidInput(_))));
    }
}

#[test]
fn rejects_state_matrix_and_work_overruns_and_extent_overflow() {
    let terms = strassen_2x2();
    let default = TcsLimits::default();
    for limits in [
        TcsLimits {
            max_states: 6,
            ..default
        },
        TcsLimits {
            max_matrix_entries: 63,
            ..default
        },
        TcsLimits {
            max_work: 63,
            ..default
        },
    ] {
        assert!(matches!(
            verify_brent(square(2), &terms, &limits),
            Err(TcsError::LimitExceeded(_))
        ));
    }
    let unlimited = TcsLimits {
        max_states: usize::MAX,
        max_matrix_entries: usize::MAX,
        max_work: usize::MAX,
    };
    let overflowing_tensor = MatrixMultiplicationShape {
        rows: 1 << (usize::BITS / 2),
        inner: 1,
        cols: 1,
    };
    for shape in [square(usize::MAX), overflowing_tensor] {
        assert!(matches!(
            verify_brent(shape, &[], &unlimited),
            Err(TcsError::LimitExceeded(_))
        ));
    }
}

fn square(side: usize) -> MatrixMultiplicationShape {
    MatrixMultiplicationShape {
        rows: side,
        inner: side,
        cols: side,
    }
}

fn q(numerator: i32, denominator: i32) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn basis(len: usize, index: usize) -> Vec<BigRational> {
    let mut result = vec![q(0, 1); len];
    result[index] = q(1, 1);
    result
}

fn scalar(left: BigRational, right: BigRational, output: BigRational) -> FactorTriple {
    FactorTriple::new(vec![left], vec![right], vec![output])
}
