use num_rational::BigRational;
use symrs_core::{ExactConstant, Expr};

use crate::topological_order::error::{TopologicalOrderError, TopologicalOrderLimits};
use crate::topological_order::fusion::catalog::{
    double_semion_category, fibonacci_category, ising_category, rep_s3_category,
    toric_code_category, vec_s3_category, zn_category, zn_twisted_category,
};
use crate::topological_order::fusion::{FusionCategory, expr_is_zero};

use super::{DrinfeldCenter, HalfEdge, Orientation, StringNetModel, TrivalentGraph, TubeAlgebra};

#[test]
fn ribbon_faces_cover_both_sides_of_each_closed_edge() {
    let cases = [
        (TrivalentGraph::theta_graph(), 2, 3, 3, 2, 0),
        (TrivalentGraph::tetrahedron(), 4, 6, 4, 3, 0),
        (TrivalentGraph::torus_minimal(), 2, 3, 1, 6, 1),
        (
            TrivalentGraph::torus_honeycomb(1, 2).unwrap(),
            4,
            6,
            2,
            6,
            1,
        ),
        (
            TrivalentGraph::torus_honeycomb(2, 3).unwrap(),
            12,
            18,
            6,
            6,
            1,
        ),
    ];
    for (graph, vertices, edges, faces, length, genus) in cases {
        assert_eq!(graph.vertices().len(), vertices);
        assert_eq!(graph.edge_count(), edges);
        assert_eq!(graph.plaquettes().len(), faces);
        assert_eq!(graph.genus(), Some(genus));
        assert!(graph.boundary_edges().is_empty());
        assert!(graph.plaquettes().iter().all(|face| face.len() == length));
        let mut sides = graph
            .plaquettes()
            .iter()
            .flatten()
            .map(|step| step.traversal())
            .collect::<Vec<_>>();
        sides.sort_unstable();
        let expected = (0..edges)
            .flat_map(|edge| {
                [Orientation::Incoming, Orientation::Outgoing]
                    .map(|direction| HalfEdge::new(edge, direction))
            })
            .collect::<Vec<_>>();
        assert_eq!(sides, expected);
    }
    for n in [1, 2, 3, 4, 6] {
        let graph = TrivalentGraph::n_gon_plaquette(n).unwrap();
        assert_eq!(graph.boundary_edges(), (n..2 * n).collect::<Vec<_>>());
        assert_eq!(graph.genus(), None);
        assert_eq!(graph.plaquettes().len(), 1);
        assert_eq!(graph.plaquettes()[0].len(), n);
    }
}

#[test]
fn malformed_graphs_and_impossible_limits_are_rejected() {
    assert!(TrivalentGraph::n_gon_plaquette(0).is_err());
    assert!(TrivalentGraph::torus_honeycomb(1, 0).is_err());
    let graph = TrivalentGraph::theta_graph();
    let mut reversed = graph.vertices().to_vec();
    reversed[1][0] = reversed[0][0];
    assert!(TrivalentGraph::from_rotation(graph.edge_count(), reversed).is_err());
    assert!(TrivalentGraph::new(graph.edge_count(), graph.vertices().to_vec(), vec![]).is_err());
    let category = toric_code_category().unwrap();
    let limits = TopologicalOrderLimits::default().with_max_hilbert_dim(3);
    assert!(matches!(
        StringNetModel::new(&category, graph, limits),
        Err(TopologicalOrderError::LimitExceeded {
            resource: "max_hilbert_dim",
            limit: 3
        })
    ));
}

#[test]
fn boundary_conditions_and_vertex_projectors_respect_non_self_dual_labels() {
    let category = zn_category(3).unwrap();
    let graph = TrivalentGraph::n_gon_plaquette(2).unwrap();
    let limits = TopologicalOrderLimits::default();
    let model =
        StringNetModel::with_boundary(&category, graph.clone(), &[(2, 1), (3, 2)], limits).unwrap();
    assert_eq!(
        model.admissible_states(),
        &[vec![0, 1, 1, 2], vec![1, 2, 1, 2], vec![2, 0, 1, 2]]
    );
    let basis = vec![vec![0, 1, 1, 2], vec![0, 1, 0, 2]];
    let vertex = model.vertex_projector_on(0, &basis).unwrap();
    assert_eq!(vertex.entry(0, 0), Some(Expr::integer(1)));
    assert_eq!(vertex.entry(1, 1), Some(Expr::integer(0)));
    assert_eq!(model.ground_state_degeneracy().unwrap(), 1);
    let empty =
        StringNetModel::with_boundary(&category, graph.clone(), &[(2, 1), (3, 0)], limits).unwrap();
    assert!(empty.admissible_states().is_empty());
    assert!(StringNetModel::with_boundary(&category, graph, &[(0, 1)], limits).is_err());
}

#[test]
fn polygon_toric_code() {
    assert_polygons(&toric_code_category().unwrap());
}

#[test]
fn polygon_double_semion() {
    assert_polygons(&double_semion_category().unwrap());
}

#[test]
fn polygon_fibonacci() {
    assert_polygons(&fibonacci_category().unwrap());
}

#[test]
fn polygon_ising() {
    assert_polygons(&ising_category().unwrap());
}

#[test]
fn polygon_z3() {
    assert_polygons(&zn_category(3).unwrap());
}

#[test]
fn twisted_and_noncommutative_orientations() {
    for category in [
        zn_twisted_category(3, 1).unwrap(),
        vec_s3_category().unwrap(),
    ] {
        let model = StringNetModel::new(
            &category,
            TrivalentGraph::n_gon_plaquette(3).unwrap(),
            TopologicalOrderLimits::default(),
        )
        .unwrap();
        assert!(model.verify_plaquette_fusion_algebra(0).unwrap());
        assert!(model.verify_projector(0).unwrap());
    }
}

#[test]
fn semion_associator_changes_a_local_loop_amplitude() {
    let input = [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0];
    let output = [0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0];
    for (category, sign) in [
        (toric_code_category().unwrap(), 1),
        (double_semion_category().unwrap(), -1),
    ] {
        let model = StringNetModel::new(
            &category,
            TrivalentGraph::n_gon_plaquette(6).unwrap(),
            TopologicalOrderLimits::default(),
        )
        .unwrap();
        let index = |state: &[usize]| {
            model
                .admissible_states()
                .iter()
                .position(|v| v == state)
                .unwrap()
        };
        let coefficient = model
            .plaquette_operator_s(0, 1)
            .unwrap()
            .entry(index(&output), index(&input))
            .unwrap();
        assert!(expr_is_zero(&(coefficient - Expr::integer(sign))));
    }
}

#[test]
fn adjacent_faces_commute() {
    for category in [
        toric_code_category().unwrap(),
        double_semion_category().unwrap(),
        fibonacci_category().unwrap(),
    ] {
        for graph in [
            TrivalentGraph::torus_honeycomb(1, 2).unwrap(),
            TrivalentGraph::tetrahedron(),
        ] {
            let model =
                StringNetModel::new(&category, graph, TopologicalOrderLimits::default()).unwrap();
            for p1 in 0..model.graph().plaquettes().len() {
                for p2 in 0..p1 {
                    assert!(
                        model.verify_commutation(p1, p2).unwrap(),
                        "category {:?}, faces {p1} and {p2}",
                        category.ring().labels()
                    );
                }
            }
        }
    }
}

#[test]
fn closed_surface_ground_spaces_and_self_adjacent_plaquette_algebra() {
    for (category, torus_deg) in [
        (toric_code_category().unwrap(), 4),
        (double_semion_category().unwrap(), 4),
        (zn_category(3).unwrap(), 9),
        (fibonacci_category().unwrap(), 4),
        (ising_category().unwrap(), 9),
        (rep_s3_category().unwrap(), 8),
    ] {
        let limits = TopologicalOrderLimits::default();
        let sphere = StringNetModel::new(&category, TrivalentGraph::tetrahedron(), limits).unwrap();
        assert_eq!(sphere.ground_state_degeneracy().unwrap(), 1);
        let torus =
            StringNetModel::new(&category, TrivalentGraph::torus_minimal(), limits).unwrap();
        assert!(
            torus.verify_plaquette_fusion_algebra(0).unwrap(),
            "{:?}",
            category.ring().labels()
        );
        assert!(
            torus.verify_projector(0).unwrap(),
            "{:?}",
            category.ring().labels()
        );
        assert_eq!(torus.ground_state_degeneracy().unwrap(), torus_deg);
        assert!(expr_is_zero(
            &(torus.plaquette_projector(0).unwrap().trace() - Expr::integer(torus_deg))
        ));
    }
}

#[test]
fn hamiltonian_lowers_the_ground_energy_by_the_face_count() {
    let model = StringNetModel::new(
        &toric_code_category().unwrap(),
        TrivalentGraph::tetrahedron(),
        TopologicalOrderLimits::default(),
    )
    .unwrap();
    let ground = model.ground_state_projector().unwrap();
    assert!(ground.multiply(&ground).unwrap().equals(&ground));
    let restricted = model.hamiltonian().unwrap().multiply(&ground).unwrap();
    let energy = -Expr::integer(model.graph().vertices().len() + model.graph().plaquettes().len());
    for (i, j, value) in ground.entries() {
        assert!(expr_is_zero(
            &(restricted.entry(i, j).unwrap() - &energy * value)
        ));
    }
}

#[test]
fn toric_code_center_modular_data() {
    let center = assert_center(
        &toric_code_category().unwrap(),
        4,
        &[
            (Expr::integer(1), Expr::integer(1)),
            (Expr::integer(1), Expr::integer(1)),
            (Expr::integer(1), Expr::integer(1)),
            (Expr::integer(1), Expr::integer(-1)),
        ],
    );
    let vacuum = tensor_unit(&center);
    let fermion = center
        .anyons()
        .iter()
        .position(|a| a.topological_spin == Expr::integer(-1))
        .unwrap();
    let bosons = (0..4)
        .filter(|&i| i != vacuum && i != fermion)
        .collect::<Vec<_>>();
    assert_sign_matrix(
        &center,
        [vacuum, bosons[0], bosons[1], fermion],
        [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]],
    );
}

#[test]
fn double_semion_center_modular_data() {
    let i = phase(1, 2);
    let minus_i = phase(-1, 2);
    let center = assert_center(
        &double_semion_category().unwrap(),
        4,
        &[
            (Expr::integer(1), Expr::integer(1)),
            (Expr::integer(1), Expr::integer(1)),
            (Expr::integer(1), i.clone()),
            (Expr::integer(1), minus_i.clone()),
        ],
    );
    let vacuum = tensor_unit(&center);
    let spin_index = |spin: &Expr| {
        center
            .t_diagonal()
            .iter()
            .position(|t| expr_is_zero(&(t - spin)))
            .unwrap()
    };
    let (a, b) = (spin_index(&i), spin_index(&minus_i));
    let boson = (0..4).find(|j| ![vacuum, a, b].contains(j)).unwrap();
    assert_sign_matrix(
        &center,
        [vacuum, a, b, boson],
        [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
    );
}

#[test]
fn fibonacci_center_modular_data() {
    let category = fibonacci_category().unwrap();
    let phi = category.ring().quantum_dimensions().unwrap()[1].clone();
    let center = assert_center(
        &category,
        7,
        &[
            (Expr::integer(1), Expr::integer(1)),
            (phi.clone(), phase(4, 5)),
            (phi.clone(), phase(-4, 5)),
            (&phi * &phi, Expr::integer(1)),
        ],
    );
    assert!(expr_is_zero(
        &(center.total_quantum_dimension() - Expr::integer(2) - phi)
    ));
}

#[test]
fn ising_center_modular_data() {
    let category = ising_category().unwrap();
    let dimensions = category.ring().quantum_dimensions().unwrap();
    let chiral_theta = [0, 1, 8];
    let expected = (0..3)
        .flat_map(|a| {
            let dimensions = &dimensions;
            (0..3).map(move |b| {
                (
                    &dimensions[a] * &dimensions[b],
                    phase(chiral_theta[a] - chiral_theta[b], 8),
                )
            })
        })
        .collect::<Vec<_>>();
    let center = assert_center(&category, 12, &expected);
    assert_eq!(center.total_quantum_dimension(), Expr::integer(4));
}

#[test]
fn rep_s3_center_modular_data() {
    let category = rep_s3_category().unwrap();
    let expected = [
        (1, 0),
        (1, 0),
        (2, 0),
        (2, 0),
        (2, 2),
        (2, -2),
        (3, 0),
        (3, 3),
    ]
    .map(|(d, theta)| (Expr::integer(d), phase(theta, 3)));
    let center = assert_center(&category, 17, &expected);
    assert_eq!(center.total_quantum_dimension(), Expr::integer(6));
}

#[test]
fn z3_center_modular_data() {
    let expected = (0..3)
        .flat_map(|flux| (0..3).map(move |charge| (Expr::integer(1), phase(2 * flux * charge, 3))))
        .collect::<Vec<_>>();
    let center = assert_center(&zn_category(3).unwrap(), 9, &expected);
    assert_eq!(center.total_quantum_dimension(), Expr::integer(3));
}

#[test]
fn centers_of_twisted_z3_and_noncommutative_vec_s3() {
    let twisted_phases =
        [0, 0, 0, 1, 4, 7, 4, 1, 7].map(|theta| (Expr::integer(1), phase(2 * theta, 9)));
    assert_center(&zn_twisted_category(3, 1).unwrap(), 9, &twisted_phases);

    let s3_phases = [
        (1, 0),
        (1, 0),
        (2, 0),
        (2, 0),
        (2, 2),
        (2, -2),
        (3, 0),
        (3, 3),
    ]
    .map(|(d, theta)| (Expr::integer(d), phase(theta, 3)));
    assert_center(&vec_s3_category().unwrap(), 36, &s3_phases);
}

fn assert_center(
    category: &FusionCategory,
    tube_dimension: usize,
    expected: &[(Expr, Expr)],
) -> DrinfeldCenter {
    let tube = TubeAlgebra::new(category).unwrap();
    let center = tube.drinfeld_center().unwrap();
    assert_eq!(tube.dim(), tube_dimension);
    assert_eq!(center.rank(), expected.len());
    assert!(center.verify_idempotents().unwrap());
    assert!(center.verify_modular_relations().unwrap());
    let mut unmatched = expected.to_vec();
    let dimensions = category.ring().quantum_dimensions().unwrap();
    let mut squared = Expr::integer(0);
    for anyon in center.anyons() {
        let i = unmatched
            .iter()
            .position(|(d, t)| {
                expr_is_zero(&(&anyon.quantum_dimension - d))
                    && expr_is_zero(&(&anyon.topological_spin - t))
            })
            .unwrap_or_else(|| panic!("unexpected anyon {anyon:?}"));
        unmatched.swap_remove(i);
        let lifted_dimension = anyon
            .flux_support
            .iter()
            .fold(Expr::integer(0), |sum, &(a, m)| {
                sum + Expr::integer(m) * &dimensions[a]
            });
        assert!(expr_is_zero(&(lifted_dimension - &anyon.quantum_dimension)));
        squared += &anyon.quantum_dimension * &anyon.quantum_dimension;
    }
    let total = center.total_quantum_dimension();
    assert!(expr_is_zero(&(squared - &total * &total)));
    let unit = tensor_unit(&center);
    for (a, row) in center.fusion_rules()[unit].iter().enumerate() {
        for (b, &n) in row.iter().enumerate() {
            assert_eq!(n, usize::from(a == b));
        }
    }
    center
}

fn tensor_unit(center: &DrinfeldCenter) -> usize {
    let total = center.total_quantum_dimension();
    center
        .s_matrix()
        .iter()
        .position(|row| {
            row.iter()
                .zip(center.anyons())
                .all(|(entry, anyon)| expr_is_zero(&(entry * &total - &anyon.quantum_dimension)))
        })
        .expect("a positive vacuum row is required")
}

fn assert_sign_matrix(center: &DrinfeldCenter, order: [usize; 4], signs: [[i32; 4]; 4]) {
    for i in 0..4 {
        for j in 0..4 {
            let entry = &center.s_matrix()[order[i]][order[j]];
            assert!(expr_is_zero(
                &(Expr::integer(2) * entry - Expr::integer(signs[i][j]))
            ));
        }
    }
}

fn phase(numerator: i32, denominator: i32) -> Expr {
    symrs::exp(
        Expr::from_normalized_rational(BigRational::new(numerator.into(), denominator.into()))
            * symrs::pi()
            * Expr::exact_constant(ExactConstant::ImaginaryUnit),
    )
}

fn assert_polygons(category: &FusionCategory) {
    for n in [1, 2, 3, 4, 6] {
        let model = StringNetModel::new(
            category,
            TrivalentGraph::n_gon_plaquette(n).unwrap(),
            TopologicalOrderLimits::default(),
        )
        .unwrap();
        assert!(
            model.verify_plaquette_fusion_algebra(0).unwrap(),
            "{n}-gon fusion"
        );
        assert!(model.verify_projector(0).unwrap(), "{n}-gon projection");
        for vertex in 0..n {
            assert!(
                model
                    .verify_vertex_plaquette_commutation(vertex, 0)
                    .unwrap()
            );
        }
        for (row, column, _) in model.plaquette_projector(0).unwrap().entries() {
            for &edge in model.graph().boundary_edges() {
                assert_eq!(
                    model.admissible_states()[row][edge],
                    model.admissible_states()[column][edge]
                );
            }
        }
    }
}
