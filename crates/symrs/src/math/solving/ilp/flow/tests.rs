use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::solving::linear_program::{LinearProgramOutcome, StandardFormLinearProgram};

use super::{FlowEdge, FlowError, FlowLimits, FlowNetwork, FlowResource};

#[test]
fn matches_min_cut_and_exact_lp_duality_with_disconnected_negative_cycles() {
    let graph = FlowNetwork::new(
        5,
        0,
        2,
        vec![
            edge(0, 1, ratio(3, 2), 10),
            edge(0, 1, ratio(3, 2), 0),
            edge(1, 2, ratio(3, 2), 0),
            edge(3, 4, ratio(1, 2), -5),
            edge(4, 3, q(2), 1),
            edge(3, 3, ratio(1, 3), -3),
        ],
    )
    .unwrap();
    let limits = FlowLimits::default();
    let mut result = graph.solve().unwrap();
    assert_eq!(
        result.edge_flows,
        vec![
            q(0),
            ratio(3, 2),
            ratio(3, 2),
            ratio(1, 2),
            ratio(1, 2),
            ratio(1, 3)
        ]
    );
    assert_eq!(result.value, ratio(3, 2));
    assert_eq!(result.cost, q(-3));
    assert_eq!(result.cost, result.cost_lower_bound);
    assert_eq!(result.value, lp_optimum(&graph, None));
    assert_eq!(result.cost, -lp_optimum(&graph, Some(&result.value)));
    assert!(graph.verify_outcome(&result, limits).unwrap());
    result.potentials.fill(q(0));
    assert!(!graph.verify_outcome(&result, limits).unwrap());
}

#[test]
fn zero_value_still_requires_cost_optimization_and_cycle_budget() {
    let graph = FlowNetwork::new(3, 0, 1, vec![edge(2, 2, q(1), -3)]).unwrap();
    let limits = FlowLimits::default();
    let result = graph.solve().unwrap();
    assert_eq!(result.value, q(0));
    assert_eq!(result.cost, q(-3));
    assert!(graph.verify_outcome(&result, limits).unwrap());
    assert_eq!(
        graph.solve_with_limits(limits.with_max_augmentations(0)),
        Err(FlowError::ResourceLimit {
            resource: FlowResource::Augmentations,
            limit: 0
        })
    );
    assert_eq!(
        graph.solve_with_limits(limits.with_max_vertices(2)),
        Err(FlowError::ResourceLimit {
            resource: FlowResource::Vertices,
            limit: 2
        })
    );
    assert_eq!(
        graph.solve_with_limits(limits.with_max_coefficient_bits(1)),
        Err(FlowError::ResourceLimit {
            resource: FlowResource::CoefficientBits,
            limit: 1
        })
    );
    assert_eq!(
        FlowNetwork::new(2, 0, 0, vec![]),
        Err(FlowError::InvalidTerminals)
    );
    assert_eq!(
        FlowNetwork::new(2, 0, 1, vec![edge(0, 2, q(1), 0)]),
        Err(FlowError::InvalidEndpoint(0))
    );
    assert_eq!(
        FlowNetwork::new(2, 0, 1, vec![edge(0, 1, q(-1), 0)]),
        Err(FlowError::NegativeCapacity(0))
    );
}

#[test]
fn agrees_with_exact_lp_on_generated_networks_with_self_loops_and_antiparallel_arcs() {
    let mut seed = 41_u32;
    let mut sample = |modulus| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((seed >> 16) as usize) % modulus
    };
    for _ in 0..40 {
        let edges = (0..7)
            .map(|_| {
                edge(
                    sample(4),
                    sample(4),
                    q(sample(3) as i64),
                    sample(5) as i64 - 2,
                )
            })
            .collect();
        let graph = FlowNetwork::new(4, 0, 3, edges).unwrap();
        let result = graph.solve().unwrap();
        assert!(
            graph
                .verify_outcome(&result, FlowLimits::default())
                .unwrap()
        );
        assert_eq!(result.value, lp_optimum(&graph, None));
        assert_eq!(result.cost, -lp_optimum(&graph, Some(&result.value)));
    }
}

fn lp_optimum(graph: &FlowNetwork, fixed_value: Option<&BigRational>) -> BigRational {
    let edges = graph.edges.len();
    let flow = 2 * edges;
    let mut matrix = vec![vec![q(0); flow + 1]; graph.vertices + edges];
    let mut rhs = vec![q(0); graph.vertices + edges];
    let mut objective = vec![q(0); flow + 1];
    matrix[graph.source][flow] -= q(1);
    matrix[graph.sink][flow] += q(1);
    for (i, edge) in graph.edges.iter().enumerate() {
        matrix[edge.from][i] += q(1);
        matrix[edge.to][i] -= q(1);
        matrix[graph.vertices + i][i] = BigRational::one();
        matrix[graph.vertices + i][edges + i] = BigRational::one();
        rhs[graph.vertices + i] = edge.capacity.clone();
        if fixed_value.is_some() {
            objective[i] = -&edge.cost;
        }
    }
    if let Some(value) = fixed_value {
        let mut row = vec![BigRational::zero(); flow + 1];
        row[flow] = BigRational::one();
        matrix.push(row);
        rhs.push(value.clone());
    } else {
        objective[flow] = BigRational::one();
    }
    let lp = StandardFormLinearProgram::new(matrix, rhs, objective).unwrap();
    let LinearProgramOutcome::Optimal(optimum) = lp.solve().unwrap() else {
        panic!("expected finite LP optimum")
    };
    optimum.objective_value
}

fn edge(from: usize, to: usize, capacity: BigRational, cost: i64) -> FlowEdge {
    FlowEdge {
        from,
        to,
        capacity,
        cost: q(cost),
    }
}

fn q(n: i64) -> BigRational {
    ratio(n, 1)
}

fn ratio(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}
