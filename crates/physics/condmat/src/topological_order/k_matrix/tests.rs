use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs::{exp, ln, pi};
use symrs_core::{ExactConstant, Expr};

use crate::topological_order::error::{TopologicalOrderError, TopologicalOrderLimits};

use super::KMatrix;
use super::{
    double_semion, e8_state, halperin, jain_hierarchy, laughlin, toric_code,
    twisted_zn_gauge_theory, zn_gauge_theory,
};

#[test]
fn laughlin_conductance_and_representative_statistics_are_exact() {
    let third = laughlin(3).unwrap();
    assert!(third.is_fermionic());
    assert_eq!(third.signature(), (1, 0, 1));
    assert_eq!(third.ground_state_degeneracy_torus(), BigInt::from(3));
    assert_eq!(third.ground_state_degeneracy(0), BigInt::from(1));
    assert_eq!(third.ground_state_degeneracy(3), BigInt::from(27));
    assert_eq!(third.hall_conductance(), Some(q(1, 3)));
    assert_eq!(third.anyon_charge(&z(&[1])).unwrap(), Some(q(1, 3)));
    assert_eq!(third.spin_vector(), z(&[1]));
    assert_eq!(third.topological_spin(&z(&[1])).unwrap(), q(1, 6));
    assert_eq!(third.raw_self_statistics(&z(&[4])).unwrap(), q(8, 3));
    assert_eq!(third.topological_spin(&z(&[4])).unwrap(), q(2, 3));
    assert_eq!(third.exchange_phase(&z(&[1])).unwrap(), phase(1, 3));
    assert_eq!(
        third.mutual_statistics(&z(&[-1]), &z(&[1])).unwrap(),
        q(2, 3)
    );
    assert_eq!(
        third.braiding_phase(&z(&[-1]), &z(&[1])).unwrap(),
        phase(-2, 3)
    );
    assert!(matches!(
        third.modular_data(TopologicalOrderLimits::default()),
        Err(TopologicalOrderError::InvalidKMatrix { .. })
    ));

    let half = laughlin(2).unwrap();
    assert!(half.is_bosonic());
    assert_eq!(half.topological_spin(&z(&[1])).unwrap(), q(1, 4));
    assert_eq!(half.topological_spin(&z(&[3])).unwrap(), q(1, 4));
    assert_eq!(
        half.exchange_phase(&z(&[1])).unwrap(),
        Expr::exact_constant(ExactConstant::ImaginaryUnit)
    );
    let data = half
        .modular_data(TopologicalOrderLimits::default())
        .unwrap();
    assert_eq!(data.gauss_sum(), phase(1, 4));
    assert_eq!(data.t_diagonal(), [phase(-1, 12), phase(5, 12)]);
    assert!(data.verify_modular_relations());
}

#[test]
fn toric_code_has_exact_modular_matrices_and_two_boundaries() {
    let limits = TopologicalOrderLimits::default();
    let k = toric_code().unwrap();
    assert!(k.is_bosonic());
    assert_eq!(k.signature(), (1, 1, 0));
    assert_eq!(k.determinant(), &BigInt::from(-4));
    assert_eq!(k.ground_state_degeneracy_torus(), BigInt::from(4));
    assert_eq!(k.topological_entanglement_entropy(), ln(Expr::integer(2)));
    let group = k.discriminant_group().unwrap();
    assert_eq!(group.invariant_factors(), z(&[2, 2]));
    assert_eq!(group.order(), &BigInt::from(4));
    let data = k.modular_data(limits).unwrap();
    assert_eq!(data.anyons(), group.elements(limits).unwrap());
    assert_eq!(data.anyons()[0], z(&[0, 0]));
    assert_eq!(spins(&k), [q(0, 1), q(0, 1), q(0, 1), q(1, 2)]);
    let s = [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]
        .map(|row| row.map(|n| Expr::rational(n, 2).unwrap()).to_vec());
    assert_eq!(data.s_matrix(), s);
    assert_eq!(data.t0_diagonal(), [1, 1, 1, -1].map(Expr::integer));
    assert_eq!(data.t_diagonal(), data.t0_diagonal());
    assert_eq!(data.t_matrix(), data.t0_matrix());
    assert_eq!(data.t_matrix()[0][1], Expr::integer(0));
    assert_eq!(data.gauss_sum(), Expr::integer(1));
    assert!(data.verify_unitarity());
    assert!(data.verify_modular_relations());
    let subgroups = k.lagrangian_subgroups(limits).unwrap();
    assert_eq!(subgroups.len(), 2);
    let generators: BTreeSet<_> = subgroups.iter().map(|h| h.generators[0].clone()).collect();
    assert_eq!(generators, BTreeSet::from([z(&[0, 1]), z(&[1, 0])]));
    assert!(k.is_gappable_boundary(limits).unwrap());
}

#[test]
fn double_semion_condenses_its_bosonic_bound_state() {
    let limits = TopologicalOrderLimits::default();
    let k = double_semion().unwrap();
    assert_eq!(k.signature(), (1, 1, 0));
    assert_eq!(k.ground_state_degeneracy_torus(), BigInt::from(4));
    assert_eq!(
        k.discriminant_group().unwrap().invariant_factors(),
        z(&[2, 2])
    );
    assert_eq!(spins(&k), [q(0, 1), q(0, 1), q(1, 4), q(3, 4)]);
    assert_eq!(
        k.exchange_phase(&z(&[0, 1])).unwrap(),
        Expr::integer(-1) * Expr::exact_constant(ExactConstant::ImaginaryUnit)
    );
    let boundaries = k.lagrangian_subgroups(limits).unwrap();
    assert_eq!(boundaries.len(), 1);
    let group = k.discriminant_group().unwrap();
    let boson = group.canonicalize(&z(&[1, 1])).unwrap();
    assert_eq!(boundaries[0].elements, [z(&[0, 0]), boson.clone()]);
    assert_eq!(boundaries[0].generators, [boson]);
    assert!(k.is_gappable_boundary(limits).unwrap());
    assert!(
        !k.is_stably_equivalent_invariants(&toric_code().unwrap())
            .unwrap()
    );
}

#[test]
fn zero_signature_and_square_order_do_not_suffice_for_a_gapped_boundary() {
    let k =
        KMatrix::from_i64(&[&[2, 0, 0, 0], &[0, 2, 0, 0], &[0, 0, -6, 0], &[0, 0, 0, -6]]).unwrap();
    assert!(k.is_bosonic());
    assert_eq!(k.signature(), (2, 2, 0));
    assert_eq!(k.ground_state_degeneracy_torus(), BigInt::from(144));
    // Every nontrivial element of order three has nonzero spin; an order-12
    // Lagrangian subgroup would have to contain such an element.
    let limits = TopologicalOrderLimits::default();
    assert!(k.lagrangian_subgroups(limits).unwrap().is_empty());
    assert!(!k.is_gappable_boundary(limits).unwrap());
    let nonsquare = KMatrix::from_i64(&[&[2, 0], &[0, -6]]).unwrap();
    assert!(
        !nonsquare
            .is_gappable_boundary(limits.with_max_lagrangian_search_order(0))
            .unwrap()
    );
}

#[test]
fn untwisted_gauge_theories_have_one_boundary_per_divisor() {
    let limits = TopologicalOrderLimits::default();
    for (n, expected) in [(1, 1), (2, 2), (3, 2), (4, 3), (6, 4), (8, 4), (12, 6)] {
        let model = zn_gauge_theory(n).unwrap();
        let subgroups = model.lagrangian_subgroups(limits).unwrap();
        assert_eq!(subgroups.len(), expected, "Z_{n}");
        for subgroup in subgroups {
            assert_eq!(subgroup.elements.len(), n as usize);
            assert_eq!(subgroup.elements[0], z(&[0, 0]));
            let group = model.discriminant_group().unwrap();
            for a in &subgroup.elements {
                assert_eq!(model.topological_spin(a).unwrap(), q(0, 1));
                for b in &subgroup.elements {
                    assert_eq!(model.mutual_statistics(a, b).unwrap(), q(0, 1));
                    assert!(subgroup.elements.contains(&group.add_cosets(a, b).unwrap()));
                }
            }
        }
    }
}

#[test]
fn smith_transforms_and_representatives_use_original_coordinates() {
    let k = KMatrix::from_i64(&[&[2, 2], &[2, 8]]).unwrap();
    let group = k.discriminant_group().unwrap();
    assert_eq!(group.smith_diagonal(), z(&[2, 6]));
    let u = group.u_matrix();
    let v = group.v_matrix();
    for (i, factor) in group.smith_diagonal().iter().enumerate() {
        for j in 0..k.dim() {
            let value: BigInt = k
                .entries()
                .iter()
                .enumerate()
                .map(|(r, row)| {
                    row.iter()
                        .enumerate()
                        .map(|(c, x)| &u[(i, r)] * x * &v[(c, j)])
                        .sum::<BigInt>()
                })
                .sum();
            assert_eq!(value, if i == j { factor.clone() } else { 0.into() });
        }
    }
    let reps = group.elements(TopologicalOrderLimits::default()).unwrap();
    assert_eq!(reps.len(), 12);
    let unique: BTreeSet<_> = reps.iter().cloned().collect();
    assert_eq!(unique.len(), 12);
    for a in &reps {
        let translated = vec![&a[0] + 4, &a[1] + 16];
        assert_eq!(group.canonicalize(&translated).unwrap(), *a);
        assert!(group.are_equivalent(a, &translated).unwrap());
        let negative = group.negate_coset(a).unwrap();
        assert_eq!(group.add_cosets(a, &negative).unwrap(), z(&[0, 0]));
    }
    assert!(!group.are_equivalent(&z(&[0, 0]), &z(&[0, 1])).unwrap());
}

#[test]
fn z3_modular_data_fixes_the_braiding_sign() {
    let k = zn_gauge_theory(3).unwrap();
    let modular = k.modular_data(TopologicalOrderLimits::default()).unwrap();
    let position = |a| modular.anyons().iter().position(|b| *b == z(a)).unwrap();
    let electric = position(&[1, 0]);
    let magnetic = position(&[0, 1]);
    assert_eq!(
        modular.s_matrix()[electric][magnetic],
        Expr::rational(1, 3).unwrap() * phase(-2, 3)
    );
    assert_eq!(modular.gauss_sum(), Expr::integer(1));
    assert!(modular.verify_unitarity());
    assert!(modular.verify_modular_relations());
}

#[test]
fn jain_and_halperin_have_exact_hall_conductance() {
    for p in [2, 3] {
        let k = jain_hierarchy(p as usize).unwrap();
        assert_eq!(k.hall_conductance(), Some(q(p, 2 * p + 1)));
        assert_eq!(k.chiral_central_charge(), p);
        assert_eq!(k.ground_state_degeneracy_torus(), (2 * p + 1).into());
    }
    let halperin = halperin(3, 3, 1).unwrap();
    assert_eq!(halperin.hall_conductance(), Some(q(1, 2)));
    let twisted = twisted_zn_gauge_theory(2, i64::MAX).unwrap();
    assert_eq!(twisted.entries()[0][0], BigInt::from(i64::MAX) * 2);
    assert_eq!(twisted.signature(), (1, 1, 0));
}

#[test]
fn e8_is_invertible_and_keeps_its_framing_phase() {
    let k = e8_state().unwrap();
    assert!(k.is_bosonic());
    assert!(k.is_unimodular());
    assert_eq!(k.determinant(), &BigInt::from(1));
    assert_eq!(k.signature(), (8, 0, 8));
    assert_eq!(k.ground_state_degeneracy_torus(), BigInt::from(1));
    assert_eq!(k.inverse()[0][0], q(4, 1));
    let group = k.discriminant_group().unwrap();
    assert!(group.is_trivial());
    assert!(group.invariant_factors().is_empty());
    assert_eq!(k.topological_entanglement_entropy(), Expr::integer(0));
    let limits = TopologicalOrderLimits::default();
    let modular = k.modular_data(limits).unwrap();
    assert_eq!(modular.s_matrix(), [vec![Expr::integer(1)]]);
    assert_eq!(modular.t_diagonal(), [phase(-2, 3)]);
    assert!(modular.verify_modular_relations());
    assert!(!k.is_gappable_boundary(limits).unwrap());
}

#[test]
fn unimodular_basis_changes_preserve_physical_invariants() {
    let w = [z(&[1, 1]), z(&[0, 1])];
    let k = toric_code()
        .unwrap()
        .with_charge_vector_i64(&[1, 2])
        .unwrap();
    let transformed = k.apply_gl_z_transform(&w).unwrap();
    assert_eq!(transformed.entries(), [z(&[0, 2]), z(&[2, 4])]);
    assert_eq!(transformed.charge_vector(), Some(z(&[1, 3]).as_slice()));
    assert_eq!(transformed.determinant(), k.determinant());
    assert_eq!(transformed.signature(), k.signature());
    assert_eq!(transformed.hall_conductance(), k.hall_conductance());
    assert_eq!(spins(&transformed), spins(&k));
    assert!(k.verify_congruence(&transformed, &w).unwrap());
    assert!(k.is_stably_equivalent_invariants(&transformed).unwrap());
    assert!(!k.verify_congruence(&double_semion().unwrap(), &w).unwrap());

    let odd = jain_hierarchy(2)
        .unwrap()
        .with_spin_vector(z(&[-3, 4]))
        .unwrap();
    let odd_transformed = odd.apply_gl_z_transform(&w).unwrap();
    assert_eq!(odd_transformed.spin_vector(), z(&[1, 1]));
    assert!(
        odd.is_stably_equivalent_invariants(&odd_transformed)
            .unwrap()
    );
}

#[test]
fn stack_combines_lattices_and_charge_only_when_supplied() {
    let a = laughlin(3).unwrap();
    let b = laughlin(-2).unwrap();
    let sum = a.stack(&b).unwrap();
    assert_eq!(sum.entries(), [z(&[3, 0]), z(&[0, -2])]);
    assert_eq!(sum.spin_vector(), z(&[1, 0]));
    assert_eq!(sum.determinant(), &BigInt::from(-6));
    assert_eq!(sum.signature(), (1, 1, 0));
    assert_eq!(sum.hall_conductance(), Some(q(-1, 6)));
    assert_eq!(
        sum.inverse(),
        vec![vec![q(1, 3), q(0, 1)], vec![q(0, 1), q(-1, 2)]]
    );
    assert!(
        a.stack(&toric_code().unwrap())
            .unwrap()
            .charge_vector()
            .is_none()
    );
}

#[test]
fn exact_pivots_handle_hyperbolic_residuals_and_large_cancellation() {
    let hyperbolic = KMatrix::from_i64(&[&[0, 1, 1], &[1, 0, 1], &[1, 1, 0]]).unwrap();
    assert_eq!(hyperbolic.signature(), (1, 2, -1));
    assert_eq!(hyperbolic.determinant(), &BigInt::from(2));
    let mixed = hyperbolic.stack(&laughlin(3).unwrap()).unwrap();
    assert_eq!(mixed.signature(), (2, 2, 0));
    assert_eq!(
        mixed.signature(),
        KMatrix::new(mixed.entries().to_vec()).unwrap().signature()
    );
    let n = BigInt::from(1) << 100_u32;
    let near_singular = KMatrix::new(vec![vec![n.clone(), &n - 1], vec![&n - 1, &n - 2]]).unwrap();
    assert_eq!(near_singular.signature(), (1, 1, 0));
    assert_eq!(near_singular.determinant(), &BigInt::from(-1));
    assert_eq!(near_singular.inverse()[1][1], BigRational::from_integer(-n));
}

#[test]
fn invalid_inputs_and_resource_limits_return_structured_errors() {
    for bad in [
        &[][..],
        &[&[1, 2][..], &[0][..]],
        &[&[2, 0], &[1, 2]],
        &[&[2, 4], &[4, 8]],
    ] {
        assert!(matches!(
            KMatrix::from_i64(bad),
            Err(TopologicalOrderError::InvalidKMatrix { .. })
        ));
    }
    let limits = TopologicalOrderLimits::default();
    let restricted = limits.with_max_k_matrix_dim(1);
    assert!(matches!(
        KMatrix::with_limits(vec![z(&[2, 0]), z(&[0, 2])], restricted),
        Err(TopologicalOrderError::LimitExceeded {
            resource: "max_k_matrix_dim",
            limit: 1
        })
    ));
    let k = toric_code().unwrap();
    assert!(matches!(
        k.anyon_charge(&[]),
        Err(TopologicalOrderError::InvalidKMatrix { .. })
    ));
    assert!(matches!(
        k.clone().with_charge_vector_i64(&[1]),
        Err(TopologicalOrderError::InvalidKMatrix { .. })
    ));
    assert!(matches!(
        k.clone().with_spin_vector(z(&[0])),
        Err(TopologicalOrderError::InvalidKMatrix { .. })
    ));
    assert!(matches!(
        k.apply_gl_z_transform(&[z(&[2, 0]), z(&[0, 1])]),
        Err(TopologicalOrderError::InvalidKMatrix { .. })
    ));
    assert!(matches!(
        k.modular_data(limits.with_max_group_order(3)),
        Err(TopologicalOrderError::LimitExceeded {
            resource: "max_group_order",
            limit: 3
        })
    ));
    assert!(matches!(
        k.lagrangian_subgroups(limits.with_max_lagrangian_search_order(3)),
        Err(TopologicalOrderError::LimitExceeded {
            resource: "max_lagrangian_search_order",
            limit: 3
        })
    ));
}

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn z(entries: &[i64]) -> Vec<BigInt> {
    entries.iter().copied().map(BigInt::from).collect()
}

fn phase(n: i64, d: i64) -> Expr {
    exp(Expr::rational(n, d).unwrap() * pi() * Expr::exact_constant(ExactConstant::ImaginaryUnit))
}

fn spins(k: &KMatrix) -> Vec<BigRational> {
    let mut result: Vec<_> = k
        .discriminant_group()
        .unwrap()
        .elements(TopologicalOrderLimits::default())
        .unwrap()
        .iter()
        .map(|a| k.topological_spin(a).unwrap())
        .collect();
    result.sort_unstable();
    result
}
