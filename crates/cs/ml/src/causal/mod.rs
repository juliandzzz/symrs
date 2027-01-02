//! Exact graphical identification, structural causal models, and influence functions.

pub mod eif;
mod graph;
mod id;
mod kernel;
pub mod scm;

pub use graph::{Admg, GraphError};
pub use id::{Hedge, IdentificationError, identify, identify_conditional};
pub use kernel::{Estimand, EvaluationError, Kernel, ObservationalLaw};

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use super::{
        Admg, EvaluationError, GraphError, IdentificationError, Kernel, ObservationalLaw, identify,
        identify_conditional,
    };

    #[test]
    fn separates_dag_forks_and_opens_colliders_by_conditioning_on_descendants() {
        let collider = Admg::new(
            &["x", "y", "c", "d"],
            &[("x", "c"), ("y", "c"), ("c", "d")],
            &[],
        )
        .unwrap();
        assert!(collider.d_separated(&["x"], &["y"], &[]).unwrap());
        assert!(!collider.d_separated(&["x"], &["y"], &["c"]).unwrap());
        assert!(!collider.d_separated(&["x"], &["y"], &["d"]).unwrap());

        let fork = Admg::new(&["x", "y", "c"], &[("c", "x"), ("c", "y")], &[]).unwrap();
        assert!(!fork.d_separated(&["x"], &["y"], &[]).unwrap());
        assert!(fork.d_separated(&["x"], &["y"], &["c"]).unwrap());
    }

    #[test]
    fn separates_mixed_paths_using_arrowheads_at_each_internal_vertex() {
        let graph = Admg::new(
            &["q", "x", "c", "g", "y", "d"],
            &[("x", "c"), ("c", "d"), ("g", "y")],
            &[("c", "g"), ("d", "g")],
        )
        .unwrap();
        assert!(graph.m_separated(&["x", "q"], &["y"], &[]).unwrap());
        assert!(!graph.m_separated(&["x", "q"], &["y"], &["d"]).unwrap());
        assert!(graph.m_separated(&["x", "q"], &["y"], &["d", "g"]).unwrap());
        assert_eq!(
            graph.d_separated(&["x"], &["y"], &[]),
            Err(GraphError::NotDag)
        );
    }

    #[test]
    fn rejects_non_admgs_and_non_disjoint_queries() {
        assert_eq!(
            Admg::new(&["x", "y"], &[("x", "y"), ("y", "x")], &[]),
            Err(GraphError::DirectedCycle),
        );
        assert_eq!(
            Admg::new(&["x", "x"], &[], &[]),
            Err(GraphError::DuplicateVertex("x".into()))
        );
        assert_eq!(
            Admg::new(&["x"], &[], &[("x", "x")]),
            Err(GraphError::SelfEdge("x".into()))
        );
        let graph = Admg::new(&["x", "y"], &[], &[]).unwrap();
        assert_eq!(
            graph.m_separated(&["x"], &["y"], &["x"]),
            Err(GraphError::OverlappingQuery("x".into()))
        );
        assert_eq!(
            identify(&graph, &["z"], &["x"]),
            Err(IdentificationError::Graph(GraphError::UnknownVertex(
                "z".into()
            )))
        );
        assert_eq!(
            identify(&graph, &[], &["x"]),
            Err(IdentificationError::EmptyOutcome)
        );
    }

    #[test]
    fn conditional_id_can_exchange_a_mediator_observation_when_joint_id_fails() {
        let graph = Admg::new(&["x", "z", "y"], &[("x", "z"), ("z", "y")], &[("x", "z")]).unwrap();
        assert!(matches!(
            identify(&graph, &["y", "z"], &["x"]),
            Err(IdentificationError::NotIdentified(_))
        ));
        let law = ObservationalLaw::new(
            &[("x", 2), ("z", 2), ("y", 2)],
            [3, 1, 2, 4, 6, 2, 3, 6].map(|n| rat(n, 27)).to_vec(),
        )
        .unwrap();
        let conditional = identify_conditional(&graph, &["y"], &["x"], &["z"]).unwrap();
        assert_eq!(conditional.given(), &["z"]);
        assert_eq!(conditional.interventions(), &["x"]);
        for x in 0..2 {
            assert_eq!(
                conditional
                    .evaluate(&law, &[("x", x), ("y", 1), ("z", 1)])
                    .unwrap(),
                rat(2, 3)
            );
        }
        assert_eq!(
            conditional.evaluate(&law, &[("x", 0), ("y", 1)]),
            Err(EvaluationError::AssignmentScope)
        );
    }

    #[test]
    fn conditional_id_normalizes_the_joint_when_a_bidirected_edge_blocks_exchange() {
        let graph = Admg::new(&["y", "z"], &[], &[("y", "z")]).unwrap();
        let law = ObservationalLaw::new(
            &[("y", 2), ("z", 2)],
            [1, 2, 3, 4].map(|n| rat(n, 10)).to_vec(),
        )
        .unwrap();
        let conditional = identify_conditional(&graph, &["y"], &[], &["z"]).unwrap();
        assert_eq!(
            conditional.evaluate(&law, &[("y", 1), ("z", 0)]).unwrap(),
            rat(3, 4)
        );
        assert!(conditional.to_string().starts_with("P(y | z) ="));
    }

    #[test]
    fn identifies_backdoor_adjustment_and_joint_marginals() {
        let graph =
            Admg::new(&["y", "x", "z"], &[("z", "x"), ("z", "y"), ("x", "y")], &[]).unwrap();
        let law = binary_law(["z", "x", "y"], |[z, x, y]| {
            bernoulli(z, 3, 4)
                * bernoulli(x, [1, 4][z], 5)
                * bernoulli(y, [[1, 7], [3, 9]][z][x], 10)
        });
        let adjusted = identify(&graph, &["y"], &["x"]).unwrap();
        assert!(matches!(adjusted.kernel(), Kernel::Sum { variables, .. } if variables == &["z"]));
        assert_eq!(
            adjusted.evaluate(&law, &[("y", 1), ("x", 1)]).unwrap(),
            rat(17, 20)
        );
        let joint = identify(&graph, &["z", "y"], &["x"]).unwrap();
        assert_eq!(
            joint
                .evaluate(&law, &[("y", 1), ("x", 1), ("z", 0)])
                .unwrap(),
            rat(7, 40)
        );
        let marginal = identify(&graph, &["z", "y"], &[]).unwrap();
        assert_eq!(
            marginal.evaluate(&law, &[("y", 1), ("z", 0)]).unwrap(),
            rat(11, 200)
        );
        assert_eq!(
            adjusted.evaluate(&law, &[("x", 1)]),
            Err(EvaluationError::AssignmentScope)
        );
        assert!(matches!(
            adjusted.evaluate(&law, &[("y", 2), ("x", 1)]),
            Err(EvaluationError::StateOutOfRange { .. })
        ));
    }

    #[test]
    fn identifies_frontdoor_with_lexically_shadowed_treatment() {
        let graph = Admg::new(&["m", "y", "x"], &[("x", "m"), ("m", "y")], &[("x", "y")]).unwrap();
        let law = binary_law(["x", "m", "y"], |[x, m, y]| {
            rat(1, 2) * bernoulli(m, [1, 3][x], 4) * bernoulli(y, [[1, 4], [6, 9]][m][x], 10)
        });
        let estimand = identify(&graph, &["y"], &["x"]).unwrap();
        for (x, expected) in [(0, rat(3, 8)), (1, rat(5, 8))] {
            let yes = estimand.evaluate(&law, &[("y", 1), ("x", x)]).unwrap();
            let no = estimand.evaluate(&law, &[("y", 0), ("x", x)]).unwrap();
            assert_eq!(yes, expected);
            assert_eq!(yes + no, BigRational::one());
        }
    }

    #[test]
    fn identifies_napkin_graph_with_trapdoor_closed_over_observational_support() {
        // Guo and Liu et al., arXiv:2512.19861, Fig. 1(a), with two latent binary roots.
        let graph = Admg::new(
            &["w", "z", "x", "y"],
            &[("w", "z"), ("z", "x"), ("x", "y")],
            &[("w", "x"), ("w", "y")],
        )
        .unwrap();
        let law = binary_law(["z", "y", "w", "x"], |[z, y, w, x]| {
            let mut mass = BigRational::zero();
            for u in 0..2 {
                for v in 0..2 {
                    mass += rat(1, 4)
                        * bernoulli(w, 1 + u + 2 * v, 5)
                        * bernoulli(z, 1 + 2 * w, 4)
                        * bernoulli(x, 1 + u + 2 * z, 5)
                        * bernoulli(y, 1 + x + 2 * v, 5);
                }
            }
            mass
        });
        let estimand = identify(&graph, &["y"], &["x"]).unwrap();
        assert!(matches!(estimand.kernel(), Kernel::Sum { variables, .. } if variables == &["z"]));
        for x in 0..2 {
            assert_eq!(
                estimand.evaluate(&law, &[("y", 1), ("x", x)]).unwrap(),
                rat(2 + x, 5)
            );
        }
    }

    #[test]
    fn nonparametric_iv_failure_returns_the_bow_hedge() {
        let graph = Admg::new(&["z", "x", "y"], &[("z", "x"), ("x", "y")], &[("x", "y")]).unwrap();
        let Err(IdentificationError::NotIdentified(hedge)) = identify(&graph, &["y"], &["x"])
        else {
            panic!("a nonparametric IV does not identify this joint intervention");
        };
        assert_eq!(hedge.larger().vertices().collect::<Vec<_>>(), ["x", "y"]);
        assert_eq!(hedge.smaller().vertices().collect::<Vec<_>>(), ["y"]);
        assert_eq!(
            hedge.larger().directed_edges().collect::<Vec<_>>(),
            [("x", "y")]
        );
        assert_eq!(
            hedge.larger().bidirected_edges().collect::<Vec<_>>(),
            [("x", "y")]
        );
        assert_eq!(hedge.roots(), &["y"]);
    }

    #[test]
    fn a_hedge_for_a_smaller_intervention_does_not_imply_joint_failure() {
        // Shpitser, arXiv:2307.03750, Fig. 1(c): the old subset criterion fails here.
        let graph = Admg::new(
            &["w", "a1", "a2", "y"],
            &[("w", "a1"), ("a1", "y"), ("a2", "y")],
            &[("w", "a2"), ("w", "y")],
        )
        .unwrap();
        assert!(matches!(
            identify(&graph, &["y"], &["a2"]),
            Err(IdentificationError::NotIdentified(_))
        ));
        let joint = identify(&graph, &["y"], &["a1", "a2"]).unwrap();
        let law = binary_law(["w", "a1", "a2", "y"], |[w, a1, a2, y]| {
            let mut mass = BigRational::zero();
            for u in 0..2 {
                for v in 0..2 {
                    mass += rat(1, 4)
                        * bernoulli(w, 1 + u + 2 * v, 5)
                        * bernoulli(a1, 1 + 2 * w, 4)
                        * bernoulli(a2, 1 + 2 * u, 4)
                        * bernoulli(y, 1 + a1 + 2 * a2 + 2 * v, 7);
                }
            }
            mass
        });
        for a1 in 0..2 {
            for a2 in 0..2 {
                assert_eq!(
                    joint
                        .evaluate(&law, &[("a1", a1), ("a2", a2), ("y", 1)])
                        .unwrap(),
                    rat(2 + a1 + 2 * a2, 7)
                );
            }
        }
    }

    #[test]
    fn exhausts_four_vertex_hedge_invariants_against_original_queries() {
        let names = ["a", "b", "c", "d"];
        let edges = [
            ("a", "b"),
            ("a", "c"),
            ("a", "d"),
            ("b", "c"),
            ("b", "d"),
            ("c", "d"),
        ];
        for directed in subsets(&edges) {
            for bidirected in subsets(&edges) {
                let graph = Admg::new(&names, &directed, &bidirected).unwrap();
                for outcome in subsets(&names).filter(|set| !set.is_empty()) {
                    for do_set in
                        subsets(&names).filter(|set| set.iter().all(|node| !outcome.contains(node)))
                    {
                        if let Err(IdentificationError::NotIdentified(hedge)) =
                            identify(&graph, &outcome, &do_set)
                        {
                            let larger = forest_vertices(hedge.larger(), hedge.roots());
                            let smaller = forest_vertices(hedge.smaller(), hedge.roots());
                            assert!(smaller.is_subset(&larger));
                            assert!(do_set.iter().any(|node| larger.contains(node)));
                            assert!(do_set.iter().all(|node| !smaller.contains(node)));
                            for edge in hedge.smaller().directed_edges() {
                                assert!(hedge.larger().directed_edges().any(|e| e == edge));
                            }
                            for edge in hedge.smaller().bidirected_edges() {
                                assert!(hedge.larger().bidirected_edges().any(|e| e == edge));
                            }
                            let mut ancestors: BTreeSet<_> = outcome.iter().copied().collect();
                            for &(from, to) in directed.iter().rev() {
                                if !do_set.contains(&to) && ancestors.contains(to) {
                                    ancestors.insert(from);
                                }
                            }
                            assert!(
                                hedge
                                    .roots()
                                    .iter()
                                    .all(|node| ancestors.contains(node.as_str()))
                            );
                        }
                    }
                }
            }
        }
    }

    fn forest_vertices<'a>(forest: &'a Admg, roots: &[String]) -> BTreeSet<&'a str> {
        let nodes: BTreeSet<_> = forest.vertices().collect();
        let mut childless = nodes.clone();
        for (parent, _) in forest.directed_edges() {
            assert!(
                childless.remove(parent),
                "a C-forest vertex has at most one child"
            );
        }
        assert_eq!(childless, roots.iter().map(String::as_str).collect());
        let mut reached = BTreeSet::from([forest.vertices().next().unwrap()]);
        while reached.len() < nodes.len() {
            let old = reached.len();
            for (left, right) in forest.bidirected_edges() {
                if reached.contains(left) || reached.contains(right) {
                    reached.extend([left, right]);
                }
            }
            assert!(reached.len() > old, "a C-forest is bidirected-connected");
        }
        nodes
    }

    fn subsets<T: Copy>(values: &[T]) -> impl Iterator<Item = Vec<T>> + '_ {
        (0..1 << values.len()).map(|mask| {
            values
                .iter()
                .enumerate()
                .filter(|(index, _)| mask & (1 << index) != 0)
                .map(|(_, value)| *value)
                .collect()
        })
    }

    fn binary_law<const N: usize>(
        names: [&str; N],
        mass: impl Fn([usize; N]) -> BigRational,
    ) -> ObservationalLaw {
        let weights = (0..1 << N)
            .map(|row| mass(std::array::from_fn(|axis| (row >> (N - 1 - axis)) & 1)))
            .collect();
        ObservationalLaw::new(&names.map(|name| (name, 2)), weights).unwrap()
    }

    fn bernoulli(state: usize, success: usize, total: usize) -> BigRational {
        rat(if state == 1 { success } else { total - success }, total)
    }

    fn rat(numerator: usize, denominator: usize) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }
}
