use symrs::math::SymbolicMatrixLimits;
use symrs::{Expr, Polynomial, Symbol, parse_expr};
use symrs_crnt::prelude::*;
use symrs_verify::smt::RelationOp;

#[test]
fn sparse_chain_uses_one_entry_per_incident_species_instead_of_dense_storage() {
    for n in [8, 64, 512] {
        let reactions = (0..n - 1).map(|i| {
            Reaction::parse(&format!("X{i:04} -> X{:04}", i + 1), Expr::integer(1)).unwrap()
        });
        let limits = NetworkLimits::default()
            .with_species(n)
            .with_reactions(n)
            .with_complexes(n);
        let network = ReactionNetwork::new_with_limits(reactions, limits).unwrap();
        let sparse = network
            .sparse_mass_action_jacobian(SparseAdLimits::default())
            .unwrap();
        assert_eq!(sparse.values().len(), 2 * (n - 1));
        assert_eq!(sparse.pattern().color_columns().unwrap().color_count(), 2);
        let limits = SymbolicMatrixLimits {
            max_input_entries: 2 * (n - 1),
            ..SymbolicMatrixLimits::default()
        };
        let jacobian = network.jacobian_with_limits(limits).unwrap();
        assert_eq!(jacobian.entry(n - 1, n - 2).unwrap(), Expr::integer(1));
        assert_eq!(jacobian.entry(n - 1, n - 1).unwrap(), Expr::integer(0));
        assert!(
            network
                .jacobian_with_limits(SymbolicMatrixLimits {
                    max_input_entries: 2 * n - 3,
                    ..limits
                })
                .is_err()
        );
    }
}

#[test]
fn catalyst_rows_and_parameter_order_survive_codegen_and_sweeps() {
    let network =
        ReactionNetwork::new([Reaction::parse("A + C -> B + C", Expr::symbol("k")).unwrap()])
            .unwrap();
    assert_eq!(
        network.mass_action_inputs(),
        ["A", "B", "C", "k"].map(Symbol::new)
    );
    assert_eq!(
        network
            .sparse_mass_action_jacobian(SparseAdLimits::default())
            .unwrap()
            .pattern()
            .row_offsets(),
        &[0, 2, 4, 4]
    );
    for count in [1, 128, 8192] {
        let k: Vec<_> = (1..=count).map(f64::from).collect();
        let grid = network
            .eval_mass_action_batch(&[
                &vec![2.0; k.len()],
                &vec![0.0; k.len()],
                &vec![3.0; k.len()],
                &k,
            ])
            .unwrap();
        for (i, rate) in k.iter().enumerate() {
            assert_eq!(
                [grid[0][i], grid[1][i], grid[2][i]],
                [-6.0 * rate, 6.0 * rate, 0.0]
            );
        }
    }
    for lang in [KernelLanguage::C99, KernelLanguage::Rust] {
        let kernel = network.emit_mass_action_kernel("rates", lang).unwrap();
        assert!(kernel.source().contains("symrs_sparse_rates"));
    }
}

#[test]
fn smt_excludes_boundary_states_and_honors_shared_rates_and_resource_limits() {
    let system = ReactionNetwork::new([
        Reaction::parse("0 -> A", Expr::symbol("k")).unwrap(),
        Reaction::parse("A -> 0", Expr::integer(1)).unwrap(),
    ])
    .unwrap()
    .steady_state_system()
    .unwrap();
    let limits = SmtLimits::default();
    assert!(system.verify_multistationarity(limits).unwrap().is_unsat());
    let region = |expr| {
        SmtFormula::atom(
            Polynomial::from_expr(&parse_expr(expr).unwrap()).unwrap(),
            RelationOp::Eq,
        )
    };
    assert!(
        system
            .verify_equilibrium_region(&[], region("A-2"), limits)
            .unwrap()
            .is_sat()
    );
    assert!(
        system
            .verify_equilibrium_region(&[], region("A"), limits)
            .unwrap()
            .is_unsat()
    );
    assert!(
        system
            .verify_equilibrium_region(&[], region("A-2"), limits.with_max_formula_nodes(0))
            .unwrap()
            .is_unknown()
    );
    let multiple = ReactionNetwork::new([
        Reaction::parse("A -> 0", Expr::integer(2)).unwrap(),
        Reaction::parse("2A -> 3A", Expr::integer(3)).unwrap(),
        Reaction::parse("3A -> 2A", Expr::integer(1)).unwrap(),
    ])
    .unwrap()
    .steady_state_system()
    .unwrap();
    assert!(multiple.verify_multistationarity(limits).unwrap().is_sat());
}

#[test]
fn putinar_bound_replays_with_the_conservation_total_and_full_orthant() {
    let system = ReactionNetwork::new([
        Reaction::parse("A -> B", Expr::integer(1)).unwrap(),
        Reaction::parse("B -> A", Expr::integer(1)).unwrap(),
    ])
    .unwrap()
    .steady_state_system()
    .unwrap();
    let poly = |s| Polynomial::from_expr(&parse_expr(s).unwrap()).unwrap();
    let bound = poly("A-1");
    let proof = system
        .certify_equilibrium_invariant(&[Expr::integer(2)], &bound, 2, SosOptions::default())
        .unwrap()
        .unwrap();
    let mut equations: Vec<_> = system.equations().cloned().collect();
    equations.push(poly("A+B-2"));
    assert!(
        proof
            .verify(&bound, &[poly("A"), poly("B")], &equations)
            .unwrap()
    );
    assert!(
        !proof
            .verify(&poly("A-2"), &[poly("A"), poly("B")], &equations)
            .unwrap()
    );
    assert!(
        system
            .certify_equilibrium_invariant(&[], &bound, 2, SosOptions::default())
            .is_err()
    );
}
