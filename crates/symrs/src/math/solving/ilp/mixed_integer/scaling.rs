//! End-to-end mixed-integer scaling and certificate replay.

use super::{LinearProgramLimits, MilpLimits, MilpOutcome, MixedIntegerLinearProgram};
use num_rational::BigRational;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    Original,
    Reordered,
    Dependent,
    Scaled,
    Shifted,
}

const LAYOUTS: [Layout; 5] = [
    Layout::Original,
    Layout::Reordered,
    Layout::Dependent,
    Layout::Scaled,
    Layout::Shifted,
];

#[test]
fn binary_packing_matches_capacity_dynamic_program() {
    for n in [10, 20, 30] {
        for layout in LAYOUTS {
            let weights: Vec<_> = (0..n).map(|i| 3 + 7 * i % 13).collect();
            let profits: Vec<_> = (0..n).map(|i| 4 + 11 * i % 17).collect();
            let capacity =
                weights.iter().sum::<usize>() / 3 + 2 * usize::from(layout == Layout::Shifted);
            let mut optimum = vec![0; capacity + 1];
            let mut matrix = vec![vec![0; 2 * n + 1]; n + 1];
            let mut objective = vec![0; 2 * n + 1];
            for (i, (&weight, &profit)) in weights.iter().zip(&profits).enumerate() {
                for c in (weight..=capacity).rev() {
                    optimum[c] = optimum[c].max(optimum[c - weight] + profit);
                }
                matrix[0][i] = weight;
                matrix[i + 1][i] = 1;
                matrix[i + 1][i + n] = 1;
                objective[i] = profit;
            }
            matrix[0][2 * n] = 1;
            let mut rhs = vec![1; n + 1];
            rhs[0] = capacity;
            let model = model_for_layout(matrix, rhs, &objective, n, layout);
            // A binary split fixes one coordinate: at most n extra slacks per path.
            let limits = MilpLimits::unbounded().with_relaxation_limits(
                LinearProgramLimits::unbounded().with_max_variables(objective.len() + n),
            );
            check(&model, limits, optimum[capacity]);
        }
    }
}

#[test]
fn assignment_matches_both_cycle_endpoints() {
    for n in [10, 20, 30] {
        let half = n / 2;
        for layout in LAYOUTS {
            let supply = 1 + usize::from(layout == Layout::Shifted);
            let mut matrix = vec![vec![0; n]; n];
            for i in 0..half {
                matrix[i][i] = 1;
                matrix[i][i + half] = 1;
                matrix[i + half][i] = 1;
                matrix[half + (i + 1) % half][i + half] = 1;
            }
            let objective: Vec<_> = (0..n).map(|i| 2 + 7 * i % 19).collect();
            let expected = supply
                * objective
                    .chunks(half)
                    .map(|v| v.iter().sum::<usize>())
                    .max()
                    .unwrap();
            let model = model_for_layout(matrix, vec![supply; n], &objective, n, layout);
            check(&model, MilpLimits::unbounded().with_max_nodes(1), expected);
        }
    }
}

fn model_for_layout(
    mut matrix: Vec<Vec<usize>>,
    mut rhs: Vec<usize>,
    objective: &[usize],
    integer_count: usize,
    layout: Layout,
) -> MixedIntegerLinearProgram {
    let mut order: Vec<_> = (0..objective.len()).collect();
    if layout == Layout::Reordered {
        order.sort_by_key(|j| j % 2 == 0);
        matrix.reverse();
        rhs.reverse();
    }
    if layout == Layout::Dependent {
        let combination = matrix[0]
            .iter()
            .zip(matrix.last().unwrap())
            .map(|(a, b)| a + b)
            .collect();
        let sum = rhs[0] + rhs.last().unwrap();
        matrix.extend([matrix[0].clone(), combination]);
        rhs.extend([rhs[0], sum]);
    }
    let scale = if layout == Layout::Scaled {
        BigRational::new((-2).into(), 3.into())
    } else {
        BigRational::from_integer(1.into())
    };
    let scaled = |k: usize| BigRational::from_integer(k.into()) * &scale;
    MixedIntegerLinearProgram::new(
        matrix
            .iter()
            .map(|row| order.iter().map(|&j| scaled(row[j])).collect())
            .collect(),
        rhs.into_iter().map(scaled).collect(),
        order
            .iter()
            .map(|&j| BigRational::from_integer(objective[j].into()))
            .collect(),
        order.iter().map(|&j| j < integer_count).collect(),
    )
    .unwrap()
}

fn check(model: &MixedIntegerLinearProgram, limits: MilpLimits, expected: usize) {
    let result = model.solve_with_limits(limits).unwrap();
    let MilpOutcome::Optimal(ref certificate) = result else {
        panic!("expected optimum");
    };
    assert_eq!(
        certificate.objective_value,
        BigRational::from_integer(expected.into())
    );
    assert_eq!(certificate.dual_upper_bound, certificate.objective_value);
    assert!(model.verify_outcome(&result, limits).unwrap());
}
