use num_rational::BigRational;

use super::*;
use crate::Symbol;

fn scalar(value: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::from_integer(value.into()))
}

fn variable(name: &str) -> RationalFunction {
    RationalFunction::variable(Symbol::new(name))
}

fn matrix(rows: Vec<Vec<RationalFunction>>) -> SparseRationalFunctionMatrix {
    SparseRationalFunctionMatrix::from_rows(rows).expect("rectangular sparse test matrix")
}

#[test]
fn triplet_construction_and_elementary_row_operations_are_exact() {
    let mut value = SparseRationalFunctionMatrix::from_triplets(
        2,
        3,
        vec![
            (0, 1, scalar(1)),
            (0, 1, scalar(2)),
            (0, 2, scalar(0)),
            (1, 0, scalar(4)),
        ],
    )
    .expect("triplet matrix");
    assert_eq!(value.nonzeros(), 2);
    assert_eq!(value.get(0, 1), Some(&scalar(3)));
    assert_eq!(value.get(0, 2), None);
    assert_eq!(
        value
            .iter_nonzero()
            .map(|(r, c, _)| (r, c))
            .collect::<Vec<_>>(),
        vec![(0, 1), (1, 0)]
    );

    value.swap_rows(0, 1).expect("valid row swap");
    value
        .scale_row(
            0,
            &RationalFunction::from_rational(BigRational::new(1.into(), 2.into())),
        )
        .expect("nonzero rational scaling");
    value
        .add_scaled_row(1, 0, &scalar(-3))
        .expect("row addition");
    let dense = value.to_dense().expect("small dense conversion");
    assert_eq!(
        dense.entries(),
        &[
            scalar(2),
            RationalFunction::zero(),
            scalar(0),
            scalar(-6),
            scalar(3),
            scalar(0),
        ]
    );
    let before = value.clone();
    assert_eq!(
        value.scale_row(0, &RationalFunction::zero()),
        Err(SparseMatrixError::ZeroRowScale)
    );
    assert_eq!(
        value, before,
        "a failed row operation leaves input unchanged"
    );
    assert_eq!(
        value.add_scaled_row(0, 0, &scalar(1)),
        Err(SparseMatrixError::SameRow)
    );
}

#[test]
fn constructors_reject_bad_shapes_indices_and_limits() {
    assert!(matches!(
        SparseRationalFunctionMatrix::from_rows(vec![vec![scalar(1), scalar(2)], vec![scalar(3)]]),
        Err(SparseMatrixError::RaggedRows { row: 1, .. })
    ));
    assert!(matches!(
        SparseRationalFunctionMatrix::from_triplets(1, 1, [(1, 0, scalar(1))]),
        Err(SparseMatrixError::EntryOutOfBounds { .. })
    ));
    assert!(matches!(
        SparseRationalFunctionMatrix::zeros(usize::MAX, 1),
        Err(SparseMatrixError::ResourceLimit {
            resource: SparseMatrixResource::Rows,
            ..
        })
    ));
    let limits = SparseMatrixLimits {
        max_input_entries: 1,
        ..SparseMatrixLimits::default()
    };
    assert!(matches!(
        SparseRationalFunctionMatrix::from_triplets_with_limits(
            1,
            2,
            [(0, 0, scalar(1)), (0, 1, scalar(1))],
            limits
        ),
        Err(SparseMatrixError::ResourceLimit {
            resource: SparseMatrixResource::InputEntries,
            limit: 1
        })
    ));
}

#[test]
fn rank_nullspace_and_solve_match_dense_certificates() {
    let x = variable("x");
    let rectangular = matrix(vec![
        vec![scalar(1), x.clone(), RationalFunction::zero()],
        vec![
            RationalFunction::zero(),
            RationalFunction::zero(),
            scalar(1),
        ],
    ]);
    let dense_rectangular = rectangular.to_dense().expect("dense equivalent");
    assert_eq!(rectangular.rank().expect("sparse rank"), 2);
    assert_eq!(
        rectangular.rank().expect("repeat sparse rank"),
        dense_rectangular.rank().expect("dense rank")
    );
    let kernel = rectangular.nullspace_basis().expect("sparse nullspace");
    let dense_kernel = dense_rectangular
        .nullspace_basis()
        .expect("dense nullspace");
    assert_eq!(kernel.to_dense().expect("dense kernel"), dense_kernel);
    let residual = dense_rectangular
        .mul(&kernel.to_dense().expect("dense kernel"))
        .expect("kernel product");
    assert_eq!(
        residual.entries(),
        &[RationalFunction::zero(), RationalFunction::zero()]
    );
    assert_eq!(kernel.shape(), (3, 1));
    assert_eq!(kernel.get(0, 0), Some(&x.neg()));
    assert_eq!(kernel.get(1, 0), Some(&scalar(1)));

    let coefficients = matrix(vec![vec![x.clone(), scalar(1)], vec![scalar(1), x.clone()]]);
    let rhs = SparseRationalFunctionMatrix::identity(2).expect("identity RHS");
    let solution = coefficients.solve(&rhs).expect("nonsingular exact solve");
    let dense_coefficients = coefficients.to_dense().expect("dense coefficients");
    let dense_rhs = rhs.to_dense().expect("dense rhs");
    let dense_solution = solution.to_dense().expect("dense solution");
    assert_eq!(
        dense_coefficients.mul(&dense_solution).expect("Ax product"),
        dense_rhs
    );
    assert_eq!(
        dense_solution,
        dense_coefficients.solve(&dense_rhs).expect("dense solve")
    );

    let pivoted = matrix(vec![
        vec![RationalFunction::zero(), x],
        vec![scalar(1), scalar(1)],
    ]);
    let pivoted_rhs = matrix(vec![vec![scalar(1)], vec![scalar(2)]]);
    let pivoted_solution = pivoted
        .solve(&pivoted_rhs)
        .expect("exact row-pivoted solve");
    let dense_pivoted = pivoted.to_dense().expect("dense pivoted matrix");
    let dense_pivoted_rhs = pivoted_rhs.to_dense().expect("dense pivoted RHS");
    let dense_pivoted_solution = pivoted_solution.to_dense().expect("dense pivoted solution");
    assert_eq!(
        dense_pivoted
            .mul(&dense_pivoted_solution)
            .expect("pivoted Ax product"),
        dense_pivoted_rhs
    );
    assert_eq!(
        dense_pivoted.rank().expect("dense pivoted rank"),
        pivoted.rank().expect("sparse pivoted rank")
    );
}

#[test]
fn zero_singular_and_empty_shapes_have_exact_rank_and_errors() {
    let zero = SparseRationalFunctionMatrix::zeros(3, 4).expect("zero matrix");
    assert_eq!(zero.rank().expect("zero rank"), 0);
    assert_eq!(
        zero.rank().expect("sparse zero rank"),
        zero.to_dense()
            .expect("dense zero")
            .rank()
            .expect("dense zero rank")
    );
    assert_eq!(
        zero.nullspace_basis().expect("zero kernel"),
        SparseRationalFunctionMatrix::identity(4).expect("identity kernel")
    );

    let singular = matrix(vec![vec![scalar(1), scalar(2)], vec![scalar(2), scalar(4)]]);
    assert_eq!(singular.rank().expect("singular rank"), 1);
    assert_eq!(
        singular.rank().expect("sparse singular rank"),
        singular
            .to_dense()
            .expect("dense singular matrix")
            .rank()
            .expect("dense singular rank")
    );
    assert_eq!(
        singular.solve(&SparseRationalFunctionMatrix::identity(2).expect("identity")),
        Err(SparseMatrixError::Singular)
    );

    let no_rows = SparseRationalFunctionMatrix::zeros(0, 3).expect("empty equation matrix");
    assert_eq!(no_rows.rank().expect("empty rank"), 0);
    assert_eq!(
        no_rows.rank().expect("sparse empty rank"),
        no_rows
            .to_dense()
            .expect("dense empty matrix")
            .rank()
            .expect("dense empty rank")
    );
    assert_eq!(
        no_rows.nullspace_basis().expect("free variables"),
        SparseRationalFunctionMatrix::identity(3).expect("free-variable basis")
    );
    let rhs = SparseRationalFunctionMatrix::zeros(0, 2).expect("empty RHS");
    assert_eq!(
        SparseRationalFunctionMatrix::zeros(0, 0)
            .expect("empty coefficient matrix")
            .solve(&rhs)
            .expect("unique empty solution")
            .shape(),
        (0, 2)
    );
}

#[test]
fn fill_and_field_operation_limits_return_errors_not_partial_results() {
    let value = matrix(vec![vec![scalar(2), scalar(1)], vec![scalar(1), scalar(1)]]);
    let limits = SparseMatrixLimits {
        max_field_operations: 0,
        ..SparseMatrixLimits::default()
    };
    assert!(matches!(
        value.rank_with_limits(limits),
        Err(SparseMatrixError::ResourceLimit {
            resource: SparseMatrixResource::FieldOperations,
            limit: 0
        })
    ));
    let limits = SparseMatrixLimits {
        max_nonzeros: 1,
        ..SparseMatrixLimits::default()
    };
    assert!(matches!(
        SparseRationalFunctionMatrix::from_triplets_with_limits(
            1,
            2,
            [(0, 0, scalar(1)), (0, 1, scalar(1))],
            limits
        ),
        Err(SparseMatrixError::ResourceLimit {
            resource: SparseMatrixResource::Nonzeros,
            limit: 1
        })
    ));
}

#[test]
fn tridiagonal_elimination_keeps_linear_sparsity() {
    let size = 128;
    let mut triplets = Vec::with_capacity(size * 3 - 2);
    for row in 0..size {
        triplets.push((row, row, scalar(2)));
        if row + 1 < size {
            triplets.push((row, row + 1, scalar(-1)));
            triplets.push((row + 1, row, scalar(-1)));
        }
    }
    let value = SparseRationalFunctionMatrix::from_triplets(size, size, triplets)
        .expect("sparse tridiagonal");
    let (echelon, pivots, statistics) = value.echelon_form().expect("sparse elimination");
    assert_eq!(pivots.len(), size);
    assert_eq!(statistics.field_operations, 3 * (size - 1));
    assert_eq!(statistics.peak_nonzeros, 3 * size - 2);
    assert_eq!(echelon.nonzeros(), 2 * size - 1);
    assert_eq!(statistics.peak_nonzeros, value.nonzeros());
}
