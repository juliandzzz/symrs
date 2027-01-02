use num_rational::BigRational;
use symrs_algebra::{RationalFunction, SparseRationalFunctionMatrix, Symbol};

pub(super) fn ibp_system(
    size: usize,
) -> (
    SparseRationalFunctionMatrix,
    Vec<RationalFunction>,
    Vec<RationalFunction>,
) {
    let t = RationalFunction::variable(Symbol::new("t"));
    let affine = |constant| t.add(&integer(constant)).unwrap();
    let backward = affine(3).div(&affine(11)).unwrap();
    let forward = affine(-7);
    // A chain of sectors with within-sector feedback and forward couplings.
    let entries = (0..size).flat_map(|i| {
        [
            (i, i, affine(31 + i as i64)),
            (i, i + 1, forward.clone()),
            (i, i + 3, integer(2 + (i % 3) as i64)),
        ]
        .into_iter()
        .filter(move |&(_, column, _)| column < size)
        .chain((i % 2 == 1).then(|| (i, i - 1, backward.clone())))
    });
    let matrix = SparseRationalFunctionMatrix::from_triplets(size, size, entries).unwrap();
    let expected: Vec<_> = (0..size)
        .map(|i| affine(5 + i as i64).div(&affine(29)).unwrap())
        .collect();
    let mut rhs = vec![RationalFunction::zero(); size];
    for (row, column, value) in matrix.iter_nonzero() {
        rhs[row] = rhs[row]
            .add(&value.mul(&expected[column]).unwrap())
            .unwrap();
    }
    (matrix, rhs, expected)
}

fn integer(value: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::from_integer(value.into()))
}
