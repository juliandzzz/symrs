use num_bigint::BigInt;

use super::{TotalUnimodularity, TuError, TuLimits, TuMethod, recognize_total_unimodularity};

#[test]
fn directed_incidence_is_tu_and_odd_cycle_incidence_is_not() {
    let directed = matrix(&[[1, 0, -1], [-1, 1, 0], [0, -1, 1]]);
    let odd_cycle = matrix(&[[0, 1, 1], [1, 1, 0], [1, 0, 1]]);
    for method in [TuMethod::AllMinors, TuMethod::GhouilaHouri] {
        assert_eq!(
            recognize_total_unimodularity(&directed, method, TuLimits::default()).unwrap(),
            TotalUnimodularity::Yes
        );
    }
    assert_eq!(
        recognize_total_unimodularity(&odd_cycle, TuMethod::AllMinors, TuLimits::default())
            .unwrap(),
        TotalUnimodularity::NonUnimodularMinor {
            rows: vec![0, 1, 2],
            columns: vec![0, 1, 2],
            determinant: (-2).into()
        }
    );
    assert_eq!(
        recognize_total_unimodularity(&odd_cycle, TuMethod::GhouilaHouri, TuLimits::default())
            .unwrap(),
        TotalUnimodularity::UnsignableRows(vec![0, 1, 2])
    );
}

#[test]
fn recognizers_agree_exhaustively_on_ternary_two_by_three_matrices() {
    for mut id in 0..3_usize.pow(6) {
        let mut entries = [[0; 3]; 2];
        for x in entries.iter_mut().flatten() {
            *x = [-1, 0, 1][id % 3];
            id /= 3;
        }
        let sample = matrix(&entries);
        let decide = |method| {
            recognize_total_unimodularity(&sample, method, TuLimits::default()).unwrap()
                == TotalUnimodularity::Yes
        };
        assert_eq!(decide(TuMethod::AllMinors), decide(TuMethod::GhouilaHouri));
    }
}

#[test]
fn input_shape_entry_and_budget_boundaries() {
    let a = matrix(&[[1, 0], [1, 1]]);
    let limits = TuLimits::default();
    for method in [TuMethod::AllMinors, TuMethod::GhouilaHouri] {
        assert_eq!(
            recognize_total_unimodularity(&a, method, limits.with_max_checks(0)),
            Err(TuError::CheckLimit { limit: 0 })
        );
        assert_eq!(
            recognize_total_unimodularity(&a, method, limits.with_max_dimension(1)),
            Err(TuError::DimensionLimit { limit: 1 })
        );
        assert_eq!(
            recognize_total_unimodularity(&[vec![1.into()], vec![]], method, limits),
            Err(TuError::Ragged(1))
        );
        let large: BigInt = BigInt::from(1) << 1000;
        assert_eq!(
            recognize_total_unimodularity(&[vec![large]], method, limits).unwrap(),
            TotalUnimodularity::NonUnitEntry { row: 0, column: 0 }
        );
        assert_eq!(
            recognize_total_unimodularity(&[Vec::new(), Vec::new()], method, limits).unwrap(),
            TotalUnimodularity::Yes
        );
    }
}

fn matrix<const N: usize>(a: &[[i64; N]]) -> Vec<Vec<BigInt>> {
    a.iter()
        .map(|row| row.iter().copied().map(BigInt::from).collect())
        .collect()
}
