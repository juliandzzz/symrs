//! Exact rotation and permutation intertwiners, graph filters, and ReLU robustness.
//!
//! - [`so3`] couples integer-spin spherical irreps and changes triple-coupling order.
//! - [`permutation`] constructs finite symmetric-group orbit bases. Equivariance
//!   means the map kernel is constant on simultaneous index orbits; entries
//!   are in the same orbit exactly when they induce the same set partition.
//! - [`graph`] filters signals with Laplacian polynomials and certifies decay
//!   to the componentwise mean.
//! - [`robustness`] checks rational affine/ReLU networks against linear output bounds.

pub mod graph;
pub mod permutation;
pub mod robustness;
pub mod so3;

#[cfg(test)]
mod tests {
    use num_bigint::BigUint;
    use num_rational::BigRational;
    use num_traits::{One, Zero};
    use symrs::Expr;

    use super::permutation::{PartitionError, PermutationBasis, SetPartition, bell_number};
    use super::so3::{
        AngularLimits, CouplingError, So3Irrep, TensorProductBasis, recoupling_coefficient,
        wigner_3j, wigner_6j,
    };

    #[test]
    fn vector_tensor_product_has_scalar_vector_and_quadrupole_channels() {
        let [scalar, vector, quadrupole] = [0, 1, 2].map(So3Irrep::new);
        let basis = TensorProductBasis::new(vector, vector).unwrap();
        let limits = AngularLimits::default();
        assert_eq!(
            basis.channels().collect::<Vec<_>>(),
            [scalar, vector, quadrupole]
        );
        assert_eq!(basis.channels().map(So3Irrep::dimension).sum::<u64>(), 9);
        assert_eq!(
            basis.coupled_state(quadrupole, 2, limits).unwrap(),
            [([1, 1], Expr::integer(1))]
        );
        assert_eq!(
            basis.coupled_state(vector, 0, limits).unwrap(),
            [([-1, 1], radical(-1, 2, 2)), ([1, -1], radical(1, 2, 2))]
        );
        assert_eq!(
            basis.coupled_state(scalar, 0, limits).unwrap(),
            [
                ([-1, 1], radical(1, 3, 3)),
                ([0, 0], radical(-1, 3, 3)),
                ([1, -1], radical(1, 3, 3)),
            ]
        );
        assert!(matches!(
            basis.coupled_state(scalar, 1, limits),
            Err(CouplingError::MagneticWeight { .. })
        ));
        assert_eq!(
            basis.coupled_state(So3Irrep::new(3), 0, limits),
            Err(CouplingError::MissingChannel(3))
        );
        assert_eq!(
            TensorProductBasis::new(So3Irrep::new(u32::MAX), vector),
            Err(CouplingError::DegreeOverflow)
        );
    }

    #[test]
    fn three_leg_invariants_and_triple_recoupling_follow_condon_shortley() {
        let [scalar, vector] = [0, 1].map(So3Irrep::new);
        let limits = AngularLimits::default();
        assert_eq!(
            wigner_3j([vector, vector, scalar], [0, 0, 0], limits).unwrap(),
            radical(-1, 3, 3)
        );
        assert!(
            wigner_3j([vector; 3], [i64::MIN, 0, 0], limits)
                .unwrap()
                .is_zero()
        );
        assert_eq!(
            wigner_6j([[vector; 3]; 2], limits).unwrap(),
            Expr::rational(1, 6).unwrap()
        );
        assert_eq!(
            recoupling_coefficient([vector; 3], [vector; 2], vector, limits).unwrap(),
            Expr::rational(1, 2).unwrap()
        );
        assert_eq!(
            recoupling_coefficient([vector; 3], [scalar, vector], vector, limits).unwrap(),
            radical(-1, 3, 3)
        );
        assert_eq!(
            recoupling_coefficient([vector; 3], [vector; 2], scalar, limits).unwrap(),
            Expr::integer(1)
        );
        assert!(
            recoupling_coefficient([vector; 3], [scalar; 2], scalar, limits)
                .unwrap()
                .is_zero()
        );
    }

    #[test]
    fn orbit_dimension_is_bell_or_finite_stirling_sum() {
        for (order, bell) in [1_u32, 1, 2, 5, 15, 52, 203].into_iter().enumerate() {
            assert_eq!(bell_number(order), BigUint::from(bell));
        }
        for (nodes, count) in [0_u32, 1, 8, 14, 15, 15].into_iter().enumerate() {
            let basis = PermutationBasis::new(nodes, 2, 2).unwrap();
            assert_eq!(basis.dimension(), BigUint::from(count));
            assert_eq!(basis.tensors().count(), count as usize);
        }
        let scalar = PermutationBasis::new(0, 0, 0).unwrap();
        assert_eq!(scalar.dimension(), BigUint::one());
        let tensor = scalar.tensors().next().unwrap();
        assert!(tensor.contains(&[], &[]).unwrap());
        assert_eq!(tensor.apply(&[int(5)]).unwrap(), [int(5)]);
    }

    #[test]
    fn partition_tensors_are_disjoint_and_cover_all_finite_orbits() {
        for n in 1..=4 {
            let tensors: Vec<_> = PermutationBasis::new(n, 2, 2).unwrap().tensors().collect();
            assert!(
                tensors
                    .windows(2)
                    .all(|p| p[0].partition().labels() < p[1].partition().labels())
            );
            let mut visited = vec![false; tensors.len()];
            for row in 0..n * n {
                for col in 0..n * n {
                    let mut hits = tensors.iter().enumerate().filter(|(_, t)| {
                        t.contains(&[row / n, row % n], &[col / n, col % n])
                            .unwrap()
                    });
                    visited[hits.next().unwrap().0] = true;
                    assert!(hits.next().is_none());
                }
            }
            assert!(visited.into_iter().all(|seen| seen));
        }
    }

    #[test]
    fn orbit_contraction_matches_dense_reference_and_commutes_with_relabeling() {
        let n = 3;
        let permutation = [2, 0, 1];
        let input: Vec<_> = (0..9).map(int).collect();
        let mut permuted = vec![BigRational::zero(); input.len()];
        for i in 0..n {
            for j in 0..n {
                permuted[permutation[i] * n + permutation[j]] = input[i * n + j].clone();
            }
        }
        for tensor in PermutationBasis::new(n, 2, 1).unwrap().tensors() {
            let got = tensor.apply(&input).unwrap();
            let permuted_got = tensor.apply(&permuted).unwrap();
            for vertex in 0..n {
                let want: BigRational = input
                    .iter()
                    .enumerate()
                    .filter_map(|(k, value)| {
                        tensor
                            .contains(&[vertex], &[k / n, k % n])
                            .unwrap()
                            .then_some(value)
                    })
                    .sum();
                assert_eq!(got[vertex], want);
                assert_eq!(permuted_got[permutation[vertex]], want);
            }
        }
    }

    #[test]
    fn partition_constructors_and_tensor_inputs_enforce_orbit_boundaries() {
        assert!(matches!(
            SetPartition::new(vec![0, 2]),
            Err(PartitionError::InvalidLabel { .. })
        ));
        let basis = PermutationBasis::new(1, 1, 1).unwrap();
        assert!(matches!(
            basis.tensor(SetPartition::new(vec![0, 1]).unwrap()),
            Err(PartitionError::TooManyBlocks { .. })
        ));
        assert!(matches!(
            basis.tensor(SetPartition::new(vec![0]).unwrap()),
            Err(PartitionError::PartitionOrder { .. })
        ));
        let t = basis
            .tensor(SetPartition::new(vec![0, 0]).unwrap())
            .unwrap();
        assert_eq!(t.apply(&[int(-3)]).unwrap(), [int(-3)]);
        assert_eq!(
            t.apply(&[BigRational::new_raw(1.into(), 0.into())]),
            Err(PartitionError::InvalidRational { index: 0 })
        );
        assert!(matches!(
            t.contains(&[1], &[0]),
            Err(PartitionError::VertexRange { .. })
        ));
        assert!(matches!(
            t.contains(&[0], &[]),
            Err(PartitionError::IndexRank { .. })
        ));
        assert!(matches!(
            t.apply(&[]),
            Err(PartitionError::InputLength { .. })
        ));
        assert_eq!(
            PermutationBasis::new(1, usize::MAX, 1),
            Err(PartitionError::RankOverflow)
        );
        let oversized = PermutationBasis::new(usize::MAX, 2, 0)
            .unwrap()
            .tensors()
            .next()
            .unwrap();
        assert_eq!(
            oversized.apply(&[]),
            Err(PartitionError::TensorSizeOverflow)
        );
    }

    #[test]
    fn tensor_contraction_propagates_timeout() {
        let tensor = PermutationBasis::new(3, 1, 1)
            .unwrap()
            .tensor(SetPartition::new(vec![0, 1]).unwrap())
            .unwrap();
        let interrupted = symrs::with_timeout(std::time::Duration::ZERO, || {
            tensor.apply(&[int(1), int(2), int(3)])
        });
        assert_eq!(
            interrupted,
            Err(PartitionError::Cancelled(symrs::Cancelled::timeout()))
        );
    }

    #[test]
    fn tensor_output_capacity_fails_before_contraction() {
        let unreservable = PermutationBasis::new(usize::MAX, 0, 1)
            .unwrap()
            .tensors()
            .next()
            .unwrap();
        assert_eq!(
            unreservable.apply(&[int(1)]),
            Err(PartitionError::OutputCapacity {
                entries: usize::MAX
            })
        );
    }

    fn radical(numerator: i64, denominator: i64, radicand: i64) -> Expr {
        Expr::mul([
            Expr::rational(numerator, denominator).unwrap(),
            Expr::pow_rational(
                Expr::integer(radicand),
                BigRational::new(1.into(), 2.into()),
            )
            .unwrap(),
        ])
    }

    fn int(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }
}
