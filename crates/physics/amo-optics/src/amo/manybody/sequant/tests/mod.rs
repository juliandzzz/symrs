//! Regression examples for generalized electronic-structure networks.

mod fock;

use super::super::Reference::{RestrictedClosedShell, SpinOrbital};
use super::*;
use LadderKind::{Annihilate as A, Create as C};
use num_traits::One;

#[test]
fn spin_free_hole_particle_bubble_has_one_closed_spin_line() {
    let network = Network {
        output_rank: 2,
        axes: vec![Space::occupied().into(), Space::virtuals().into()],
        factors: vec![],
    };
    let blocks = [vec![(C, 0), (A, 1)], vec![(C, 1), (A, 0)]];
    let vacuum = |reference| {
        wick(
            &network,
            &blocks,
            Vacuum::Fermi,
            reference,
            Contractions::Full,
        )
        .unwrap()
    };
    assert_eq!(
        vacuum(SpinOrbital),
        Expansion::from([(network.clone(), BigRational::one())])
    );
    assert_eq!(
        vacuum(RestrictedClosedShell),
        Expansion::from([(network, BigRational::from_integer(2.into()))])
    );
}

#[test]
fn dlpno_doubles_direct_exchange_collect_without_expanding_pair_domains() {
    // The pair is an inactive/active occupied block; exchanging its holes is forbidden.
    let i: Axis = Space::from([Sector::InactiveOccupied]).into();
    let j: Axis = Space::from([Sector::ActiveOccupied]).into();
    let p = Axis {
        basis: Basis::Pno,
        parents: vec![0, 1],
        space: Space::virtuals(),
    };
    let mut network = Network {
        output_rank: 2,
        axes: vec![i, j, p.clone(), p.clone(), p.clone(), p],
        factors: vec![
            Factor::tensor("g", [0, 1, 2, 3]),
            Factor::tensor("t", [4, 5, 0, 1]),
        ],
    };
    let blocks = [
        vec![(C, 0), (C, 1), (A, 3), (A, 2)],
        vec![(C, 4), (C, 5), (A, 1), (A, 0)],
    ];
    let pair = |net: &Network, permutation: [usize; 2]| {
        let mut t = net.clone();
        t.axes.truncate(4);
        t.factors[1].axes[..2].copy_from_slice(&permutation);
        t
    };
    let spatial = wick(
        &network,
        &blocks,
        Vacuum::Fermi,
        RestrictedClosedShell,
        Contractions::Full,
    )
    .unwrap();
    assert_eq!(
        spatial,
        simplify([
            (pair(&network, [2, 3]), integer(4)),
            (pair(&network, [3, 2]), integer(-2))
        ])
        .unwrap()
    );
    assert_eq!(spatial.len(), 2);
    // Spin-free exchange changes the spin wiring, so even symmetric orbital
    // slots do not cancel the word. The direct and exchange weights add to 2.
    let mut symmetric = network.clone();
    let Kind::Tensor { generators, .. } = &mut symmetric.factors[1].kind else {
        unreachable!()
    };
    generators.push(SignedPermutation::new([1, 0, 2, 3], Sign::Positive).unwrap());
    let closed = wick(
        &symmetric,
        &blocks,
        Vacuum::Fermi,
        RestrictedClosedShell,
        Contractions::Full,
    )
    .unwrap();
    assert_eq!(
        closed,
        simplify([(pair(&symmetric, [2, 3]), integer(2))]).unwrap()
    );
    assert_eq!(closed.len(), 1);
    for (factor, exchange) in network.factors.iter_mut().zip([[0, 1, 3, 2], [1, 0, 2, 3]]) {
        let Kind::Tensor { generators, .. } = &mut factor.kind else {
            unreachable!()
        };
        generators.push(SignedPermutation::new(exchange, Sign::Negative).unwrap());
    }
    let spin = wick(
        &network,
        &blocks,
        Vacuum::Fermi,
        SpinOrbital,
        Contractions::Full,
    )
    .unwrap();
    assert_eq!(
        spin,
        simplify([(pair(&network, [2, 3]), integer(2))]).unwrap()
    );
    assert_eq!(spin.len(), 1);
}

#[test]
fn f12_resolution_restricts_to_cabs_and_retains_ri_hyperedge() {
    let cabs = Space::from([Sector::Cabs]);
    let fitting = Space::from([Sector::Auxiliary("Coulomb".into())]);
    let ri = Network {
        output_rank: 1,
        axes: vec![
            Space::occupied().into(),
            fitting.clone().into(),
            Space::ri().into(),
            cabs.clone().into(),
        ],
        factors: vec![
            Factor::tensor("B", [0, 2, 1]),
            Factor::tensor("r12", [3, 0, 1]),
            Factor::tensor("W", [1]),
        ],
    };
    let blocks = [vec![(C, 0), (A, 2)], vec![(C, 3), (A, 0)]];
    let result = wick(
        &ri,
        &blocks,
        Vacuum::Fermi,
        RestrictedClosedShell,
        Contractions::Full,
    )
    .unwrap();
    let mut expected = ri.clone();
    expected.axes.remove(2);
    expected.factors[1].axes[0] = 2;
    assert_eq!(result, simplify([(expected, integer(2))]).unwrap());
    assert_eq!(result.len(), 1);
    let mut obs = ri;
    obs.axes[2].space = Space::occupied().union(&Space::virtuals());
    assert!(
        wick(
            &obs,
            &blocks,
            Vacuum::Fermi,
            SpinOrbital,
            Contractions::Full
        )
        .unwrap()
        .is_empty()
    );
    assert_eq!(
        wick(
            &obs,
            &[vec![(A, 1)]],
            Vacuum::True,
            SpinOrbital,
            Contractions::All
        ),
        Err(NetworkError::AuxiliaryOperator(1))
    );
}

#[test]
fn orbital_specific_diagonal_one_body_insertion_has_five_wick_terms() {
    let mut network = free(2, Space::occupied());
    for parent in [0, 1] {
        network.axes.push(Axis {
            space: Space::ri(),
            basis: Basis::Local("OSV".into()),
            parents: vec![parent],
        });
    }
    network.output_rank = 4;
    network.axes.push(Space::ri().into());
    network.factors.push(Factor::tensor("h", [4]));
    let blocks = [vec![(A, 2)], vec![(C, 4), (A, 4)], vec![(C, 3)]];
    let terms = wick(
        &network,
        &blocks,
        Vacuum::Fermi,
        SpinOrbital,
        Contractions::All,
    )
    .unwrap();
    assert_eq!(terms.len(), 5);
    let mut exact = network;
    let particles = Space::virtuals().union(&Space::from([Sector::Cabs]));
    exact.axes[4].space = particles.clone();
    for axes in [[2, 4], [4, 3]] {
        exact.factors.push(Factor {
            kind: Kind::Overlap(particles.clone()),
            axes: axes.into(),
        });
    }
    assert_eq!(
        terms
            .into_iter()
            .filter(|(net, _)| !net.factors.iter().any(Factor::is_operator))
            .collect::<Expansion>(),
        simplify([(exact, integer(1))]).unwrap()
    );
}

#[test]
fn true_vacuum_keeps_columns_and_never_contracts_within_colons() {
    let net = free(8, Space::ri());
    let blocks = [
        vec![(C, 0), (C, 1), (A, 3), (A, 2)],
        vec![(C, 4), (C, 5), (A, 7), (A, 6)],
    ];
    let terms = wick(
        &net,
        &blocks,
        Vacuum::True,
        RestrictedClosedShell,
        Contractions::All,
    )
    .unwrap();
    assert_eq!(terms.len(), 7);
    assert!(terms.values().all(One::is_one));
    let mut degrees: Vec<_> = terms
        .keys()
        .map(|n| {
            n.factors
                .iter()
                .find(|f| f.is_operator())
                .unwrap()
                .axes
                .len()
        })
        .collect();
    degrees.sort_unstable();
    assert_eq!(degrees, [4, 4, 6, 6, 6, 6, 8]);
    for vacuum in [Vacuum::True, Vacuum::Fermi] {
        assert!(
            wick(
                &net,
                &[vec![(A, 0), (C, 0)]],
                vacuum,
                SpinOrbital,
                Contractions::Full
            )
            .unwrap()
            .is_empty()
        );
    }
}

#[test]
fn fermi_projectors_are_compressed_and_hole_sign_uses_word_order() {
    let net = free(4, Space::ri());
    let terms = wick(
        &net,
        &[vec![(C, 0), (A, 1)], vec![(C, 2), (A, 3)]],
        Vacuum::Fermi,
        RestrictedClosedShell,
        Contractions::All,
    )
    .unwrap();
    assert_eq!(terms.len(), 4);
    let particles = Space::virtuals().union(&Space::from([Sector::Cabs]));
    let mut hole = net.clone();
    hole.factors = vec![
        Factor {
            kind: Kind::Delta(Space::occupied()),
            axes: vec![0, 3],
        },
        Factor {
            kind: Kind::SpinFree(Vacuum::Fermi),
            axes: vec![2, 1],
        },
    ];
    let mut bubble = net;
    bubble.factors = vec![
        Factor {
            kind: Kind::Delta(Space::occupied()),
            axes: vec![0, 3],
        },
        Factor {
            kind: Kind::Delta(particles),
            axes: vec![1, 2],
        },
    ];
    for (n, c) in simplify([(hole, integer(-1)), (bubble, integer(2))]).unwrap() {
        assert_eq!(terms[&n], c);
    }
}

#[test]
fn signed_hypergraph_isomorphism_is_independent_of_dummy_ids_and_vertex_order() {
    let mut net = Network {
        output_rank: 1,
        axes: vec![
            Space::occupied().into(),
            Space::virtuals().into(),
            Space::virtuals().into(),
            Axis {
                space: Space::active(),
                basis: Basis::Local("slice".into()),
                parents: vec![0, 1],
            },
        ],
        factors: vec![
            Factor::tensor("A", [0, 1, 1]),
            Factor::tensor("A", [0, 2, 2]),
            Factor::tensor("B", [1, 2]),
            Factor::tensor("L", [3]),
        ],
    };
    let mut permuted = net.clone();
    permuted.factors.reverse();
    permuted.axes[3].parents[1] = 2;
    for axis in permuted.factors.iter_mut().flat_map(|f| &mut f.axes) {
        if *axis == 1 || *axis == 2 {
            *axis = 3 - *axis;
        }
    }
    assert!(
        simplify([(net.clone(), integer(1)), (permuted.clone(), integer(-1))])
            .unwrap()
            .is_empty()
    );
    permuted.axes[3].parents.reverse();
    assert_eq!(
        simplify([(net.clone(), integer(1)), (permuted, integer(-1))])
            .unwrap()
            .len(),
        2
    );
    net.axes.pop();
    net.factors.pop();
    let Kind::Tensor { generators, .. } = &mut net.factors[2].kind else {
        unreachable!()
    };
    generators.push(SignedPermutation::new([1, 0], Sign::Negative).unwrap());
    assert!(simplify([(net, integer(1))]).unwrap().is_empty());
}

#[test]
fn mixed_overlap_delta_projection_is_order_independent_and_idempotent() {
    let mut net = free(3, Space::ri());
    net.axes[2].basis = Basis::Pao;
    let v = Space::virtuals();
    net.factors = vec![
        Factor {
            kind: Kind::Delta(Space::ri()),
            axes: vec![0, 1],
        },
        Factor {
            kind: Kind::Overlap(v.clone()),
            axes: vec![1, 2],
        },
    ];
    let once = simplify([(net.clone(), integer(1))]).unwrap();
    assert_eq!(once.len(), 1);
    let result = once.keys().next().unwrap();
    assert_eq!(result.factors.len(), 2);
    assert!(
        result
            .factors
            .iter()
            .any(|f| f.kind == Kind::Delta(v.clone()))
    );
    assert_eq!(once, simplify(once.clone()).unwrap());
    net.factors.reverse();
    net.factors[1].kind = Kind::Delta(v);
    net.factors[0].axes[0] = 0;
    assert_eq!(once, simplify([(net, integer(1))]).unwrap());
}

#[test]
fn dependent_delta_closure_reduces_pno_but_retains_nonorthogonal_pao() {
    let mut net = free(2, Space::occupied());
    net.output_rank = 1;
    for parent in [0, 1] {
        net.axes.push(Axis {
            space: Space::virtuals(),
            basis: Basis::Pno,
            parents: vec![parent],
        });
    }
    net.factors = vec![
        Factor {
            kind: Kind::Overlap(Space::virtuals()),
            axes: vec![2, 3],
        },
        Factor {
            kind: Kind::Delta(Space::occupied()),
            axes: vec![0, 1],
        },
        Factor::tensor("U", [2, 3]),
    ];
    let result = simplify([(net.clone(), integer(1))]).unwrap();
    let key = result.keys().next().unwrap();
    assert_eq!(key.axes.len(), 2);
    assert_eq!(key.axes[1].parents, [0]);
    assert_eq!(key.factors, [Factor::tensor("U", [1, 1])]);
    net.axes[2].basis = Basis::Pao;
    net.axes[3].basis = Basis::Pao;
    let projected = simplify([(net, integer(1))]).unwrap();
    let key = projected.keys().next().unwrap();
    assert_eq!(key.axes.len(), 3);
    assert!(
        key.factors
            .iter()
            .any(|f| matches!(f.kind, Kind::Overlap(_)))
    );
}

#[test]
fn spin_free_pauli_capacity_is_enforced_after_dummy_substitution() {
    let mut net = free(6, Space::virtuals());
    net.factors = vec![Factor {
        kind: Kind::SpinFree(Vacuum::True),
        axes: vec![0, 1, 2, 3, 4, 5],
    }];
    net.factors.push(Factor {
        kind: Kind::Delta(Space::virtuals()),
        axes: vec![0, 1],
    });
    assert_eq!(simplify([(net.clone(), integer(1))]).unwrap().len(), 1);
    net.factors.push(Factor {
        kind: Kind::Delta(Space::virtuals()),
        axes: vec![1, 2],
    });
    assert!(simplify([(net, integer(1))]).unwrap().is_empty());
    let net = free(2, Space::ri());
    assert_eq!(
        wick(
            &net,
            &[vec![(C, 0)]],
            Vacuum::Fermi,
            RestrictedClosedShell,
            Contractions::All
        ),
        Err(NetworkError::UnbalancedSpin)
    );
    assert!(
        wick(
            &net,
            &[vec![(C, 0), (C, 0)]],
            Vacuum::True,
            SpinOrbital,
            Contractions::All
        )
        .unwrap()
        .is_empty()
    );
}

#[test]
fn hyperedge_schedules_reduce_only_at_last_use_and_execute_exactly() {
    let mut net = free(3, Space::virtuals());
    net.output_rank = 2;
    net.factors = vec![
        Factor::tensor("A", [0, 2]),
        Factor::tensor("B", [1, 2]),
        Factor::tensor("C", [2, 2]),
    ];
    // The three possible first pairs cost 42, 6, 21 products respectively.
    // The last step takes 42 products and 28 additions.
    let shape = [2, 7, 3];
    let expected: Vec<_> = (0..2)
        .flat_map(|i| {
            (0..7).map(move |j| {
                (0..3)
                    .map(|k| integer((i + k + 1) * (j + k + 1) * (k + 1)) / integer(3))
                    .sum::<BigRational>()
            })
        })
        .collect();
    for strategy in [Planning::Optimal, Planning::Greedy] {
        assert_eq!(net.plan(&shape, strategy).unwrap().flops, 76usize.into());
        let values = net
            .contract(&shape, strategy, |factor, q| {
                let a = factor.axes[0];
                let b = factor.axes[1];
                if a == b {
                    integer(q[b] as i64 + 1) / integer(3)
                } else {
                    integer((q[a] + q[b] + 1) as i64)
                }
            })
            .unwrap();
        assert_eq!(values, expected);
    }
}

#[test]
fn implicit_slice_modes_survive_local_reductions_and_trace_vectors() {
    let mut net = free(1, Space::occupied());
    net.axes.push(Axis {
        basis: Basis::Pno,
        space: Space::virtuals(),
        parents: vec![0],
    });
    net.axes.push(Axis {
        basis: Basis::Local("child".into()),
        space: Space::active(),
        parents: vec![1],
    });
    net.factors = vec![
        Factor::tensor("U", [2]),
        Factor::tensor("V", [2]),
        Factor::tensor("H", [2]),
    ];
    let result = net
        .contract(&[2, 2, 3], Planning::Optimal, |_, q| {
            integer((1 + q[0] + q[1] + q[2]) as i64)
        })
        .unwrap();
    assert_eq!(result, [integer(135), integer(315)]);
    let mut trace = free(2, Space::ri());
    trace.output_rank = 1;
    trace.factors.push(Factor {
        kind: Kind::Delta(Space::active()),
        axes: vec![1, 1],
    });
    let reduced = simplify([(trace, integer(1))]).unwrap();
    let key = reduced.keys().next().unwrap();
    assert_eq!(key.axes[1].space, Space::active());
    assert_eq!(
        key.contract(&[3, 5], Planning::Optimal, |_, _| unreachable!())
            .unwrap(),
        vec![integer(5); 3]
    );
}

#[test]
fn unbounded_custom_spaces_and_greedy_plans_cross_machine_word_width() {
    let sectors = Space(
        (0..130)
            .map(|i| Sector::Custom(Orbital::Virtual, i.to_string()))
            .collect(),
    );
    assert_eq!(sectors.intersection(&sectors).0.len(), 130);
    assert_eq!(
        Space::active().union(&Space::inactive()),
        Space::occupied().union(&Space::virtuals())
    );
    let net = Network {
        output_rank: 0,
        axes: vec![sectors.into()],
        factors: vec![Factor::tensor("V", [0]); 70],
    };
    assert_eq!(
        net.plan(&[2], Planning::Greedy).unwrap().flops,
        139u32.into()
    );
    let result = net
        .contract(&[2], Planning::Greedy, |_, q| integer(1 + q[0] as i64))
        .unwrap();
    assert_eq!(
        result,
        [integer(1) + BigRational::from_integer(num_bigint::BigInt::one() << 70usize)]
    );
}

#[test]
fn cyclic_bases_bad_shape_and_cancelled_search_fail_closed() {
    let mut net = free(2, Space::ri());
    net.axes[0].basis = Basis::Pno;
    net.axes[0].parents = vec![1];
    net.axes[1].basis = Basis::Pao;
    net.axes[1].parents = vec![0];
    assert!(matches!(
        net.plan(&[1, 2], Planning::Optimal),
        Err(NetworkError::Dependency(_))
    ));
    net.axes[1].parents.clear();
    assert_eq!(
        net.plan(&[1, 0], Planning::Optimal),
        Err(NetworkError::Shape)
    );
    assert_eq!(
        net.contract(&[usize::MAX, 2], Planning::Greedy, |_, _| unreachable!()),
        Err(NetworkError::Tensor(TensorError::SizeOverflow))
    );
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(matches!(
            wick(&net, &[], Vacuum::True, SpinOrbital, Contractions::All),
            Err(NetworkError::Cancelled(_))
        ));
        assert!(matches!(
            net.plan(&[1, 2], Planning::Optimal),
            Err(NetworkError::Cancelled(_))
        ));
        assert!(matches!(
            simplify([(net, integer(1))]),
            Err(NetworkError::Cancelled(_))
        ));
    });
}

#[test]
fn private_alternating_slots_collect_factorial_matchings_exactly() {
    // ⟨a₁⋯aₙ a†ⱼ₁⋯a†ⱼₙ⟩ = (−1)^(n choose 2) det(δᵢⱼ).
    // Contracting with an alternating coefficient gives n! copies; a
    // symmetric coefficient cancels pairwise. The large case exceeds u64.
    for n in [4usize, 10, 22] {
        let mut network = free(2 * n, Space::virtuals());
        network.output_rank = n;
        let blocks = [
            (0..n).map(|i| (A, i)).collect(),
            (n..2 * n).map(|i| (C, i)).collect(),
        ];
        for sign in [Sign::Negative, Sign::Positive] {
            let generators = (1..n)
                .map(|i| {
                    let mut slots: Vec<_> = (0..n).collect();
                    slots.swap(i - 1, i);
                    SignedPermutation::new(slots, sign).unwrap()
                })
                .collect();
            network.factors = vec![Factor {
                kind: Kind::Tensor {
                    name: "T".into(),
                    generators,
                },
                axes: (n..2 * n).collect(),
            }];
            let expansion = wick(
                &network,
                &blocks,
                Vacuum::True,
                SpinOrbital,
                Contractions::Full,
            )
            .unwrap();
            if sign == Sign::Positive {
                assert!(expansion.is_empty());
                continue;
            }
            let mut expected = network.clone();
            expected.axes.truncate(n);
            expected.factors[0].axes = (0..n).collect();
            let mut weight = (1..=n)
                .map(num_bigint::BigInt::from)
                .product::<num_bigint::BigInt>();
            if n * (n - 1) / 2 % 2 == 1 {
                weight = -weight;
            }
            assert_eq!(
                expansion,
                simplify([(expected, BigRational::from_integer(weight))]).unwrap()
            );
        }
    }
}

fn free(rank: usize, space: Space) -> Network {
    Network {
        output_rank: rank,
        axes: vec![space.into(); rank],
        factors: Vec::new(),
    }
}

fn integer(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}
