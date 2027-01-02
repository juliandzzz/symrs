use symrs::math::{OptimizationError, OptimizedEvaluationError};
use symrs::{DomainCondition, Expr, Symbol};
use symrs_mechanics::prelude::*;
use symrs_sparse_ad::{
    ad::{SparseAdError, SparseBatchError, SparseMatrix},
    kernel::{KernelError, SparseStorage},
};

#[test]
fn spring_chain_coloring_recovers_mass_stiffness_and_applied_damping() {
    for n in [4, 16, 32] {
        let system = spring_chain(n);
        let vars = chain_inputs(n);
        let damping = (0..n)
            .map(|i| Expr::mul([Expr::integer(-1), Expr::symbol(format!("v{i}"))]))
            .collect::<Vec<_>>();
        let hessian = system.sparse_lagrangian_hessian(&vars[..2 * n]).unwrap();
        let jacobian = system.sparse_dynamics_jacobian(&damping, &vars).unwrap();
        assert_eq!(
            (hessian.pattern().rows(), hessian.pattern().cols()),
            (2 * n, 2 * n)
        );
        assert_eq!(
            (jacobian.pattern().rows(), jacobian.pattern().cols()),
            (n, 3 * n)
        );
        assert_eq!(hessian.values().len(), 4 * n - 2);
        assert_eq!(jacobian.values().len(), 5 * n - 2);
        assert!(hessian.pattern().star_color().unwrap().color_count() <= 4);
        assert!(jacobian.pattern().color_columns().unwrap().color_count() <= 6);
        for i in 0..n {
            let neighbors = i.saturating_sub(1)..=(i + 1).min(n - 1);
            let mut stiffness = Vec::new();
            let mut residual = Vec::new();
            for j in neighbors {
                let k = if i == j { 2 } else { -1 };
                stiffness.push((j, Expr::integer(-k)));
                residual.push((j, Expr::integer(k)));
            }
            residual.extend([(n + i, Expr::integer(1)), (2 * n + i, Expr::integer(2))]);
            assert_eq!(row(&hessian, i), stiffness);
            assert_eq!(row(&hessian, n + i), [(n + i, Expr::integer(2))]);
            assert_eq!(row(&jacobian, i), residual);
        }
    }
}

#[test]
fn both_kernel_targets_preserve_zero_residual_slots_and_input_order() {
    let coords = [0, 1].map(|i| {
        GeneralizedCoord::new(
            Symbol::new(format!("q{i}")),
            Symbol::new(format!("v{i}")),
            Symbol::new(format!("a{i}")),
        )
    });
    let system = LagrangianSystem::from_lagrangian(
        Expr::mul([Expr::symbol("v1"), Expr::symbol("v1")]),
        coords.into(),
        Symbol::new("t"),
    )
    .unwrap();
    let applied = [Expr::integer(0), Expr::symbol("u")];
    let vars = ["u", "a1"].map(Symbol::new);
    let expected = SparseMatrix::column(vec![
        Expr::integer(0),
        Expr::add([
            Expr::mul([Expr::integer(2), Expr::symbol("a1")]),
            Expr::mul([Expr::integer(-1), Expr::symbol("u")]),
        ]),
    ])
    .unwrap();
    for language in [KernelLanguage::C99, KernelLanguage::Rust] {
        let actual = system
            .emit_dynamics_kernel(&applied, &vars, "chain", language)
            .unwrap();
        let oracle = expected
            .emit_kernel(&vars, "chain", language, SparseStorage::Csr)
            .unwrap();
        assert_eq!(actual.source(), oracle.source());
    }
}

#[test]
fn batch_residuals_follow_coordinate_and_point_order_across_sweep_sizes() {
    let n = 8;
    let system = spring_chain(n);
    let applied = (0..n)
        .map(|i| Expr::symbol(format!("v{i}")))
        .collect::<Vec<_>>();
    let vars = chain_inputs(n);
    for points in [0, 1, 511, 512, 32_768] {
        let grid = (0..vars.len())
            .map(|i| {
                (0..points)
                    .map(|p| ((i + 1) * (p + i)) as f64)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let columns = grid.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let result = system
            .eval_dynamics_batch(&applied, &vars, &columns)
            .unwrap();
        assert_eq!(result.len(), n);
        for (i, row) in result.iter().enumerate() {
            assert_eq!(row.len(), points);
            for (p, value) in row.iter().enumerate() {
                let left = if i == 0 { 0.0 } else { grid[i - 1][p] };
                let right = if i + 1 == n { 0.0 } else { grid[i + 1][p] };
                let force = 2.0 * (grid[2 * n + i][p] + grid[i][p]) - left - right;
                assert_eq!(*value, force - grid[n + i][p]);
            }
        }
    }
}

#[test]
fn malformed_forces_duplicate_variables_and_guard_loss_are_rejected() {
    let system = spring_chain(1);
    let vars = chain_inputs(1);
    assert!(matches!(
        system.sparse_dynamics_jacobian(&[], &vars),
        Err(DynamicsError::Mechanics(MechanicsError::Dimension { .. }))
    ));
    assert!(matches!(
        system.sparse_lagrangian_hessian(&[vars[0].clone(), vars[0].clone()]),
        Err(DynamicsError::SparseAd(SparseAdError::DuplicateVariable(_)))
    ));
    let guard = DomainCondition::NonZero(Expr::symbol("q0"));
    let applied = [Expr::symbol("v0").with_domain_condition(guard.clone())];
    let jacobian = system.sparse_dynamics_jacobian(&applied, &vars).unwrap();
    assert!(
        jacobian
            .values()
            .iter()
            .all(|v| v.domain_conditions().contains(&guard))
    );
    assert!(matches!(
        system.emit_dynamics_kernel(&applied, &vars, "guarded", KernelLanguage::Rust),
        Err(DynamicsError::Kernel(KernelError::Codegen { .. }))
    ));
    assert!(matches!(
        system.eval_dynamics_batch(&applied, &vars, &[&[1.0][..]; 3]),
        Err(DynamicsError::Batch(SparseBatchError::Optimization(
            OptimizationError::DomainConditions
        )))
    ));
    assert!(matches!(
        system.eval_dynamics_batch(&[Expr::integer(0)], &vars, &[&[1.0], &[], &[2.0]]),
        Err(DynamicsError::Batch(SparseBatchError::Evaluation(
            OptimizedEvaluationError::RaggedColumns
        )))
    ));
}

fn row(matrix: &SparseMatrix, i: usize) -> Vec<(usize, Expr)> {
    let offsets = matrix.pattern().row_offsets();
    let range = offsets[i]..offsets[i + 1];
    matrix.pattern().column_indices()[range.clone()]
        .iter()
        .copied()
        .zip(matrix.values()[range].iter().cloned())
        .collect()
}

fn chain_inputs(n: usize) -> Vec<Symbol> {
    ["q", "v", "a"]
        .into_iter()
        .flat_map(|prefix| (0..n).map(move |i| Symbol::new(format!("{prefix}{i}"))))
        .collect()
}

// Equal masses m = 2 between unit springs with both endpoints anchored.
fn spring_chain(n: usize) -> LagrangianSystem {
    let q = |i: usize| Expr::symbol(format!("q{i}"));
    let mut terms = Vec::new();
    let mut coords = Vec::new();
    for i in 0..n {
        let v = Expr::symbol(format!("v{i}"));
        terms.push(Expr::mul([v.clone(), v]));
        terms.push(Expr::mul([Expr::integer(-1), q(i), q(i)]));
        if i > 0 {
            terms.push(Expr::mul([q(i - 1), q(i)]));
        }
        coords.push(GeneralizedCoord::new(
            Symbol::new(format!("q{i}")),
            Symbol::new(format!("v{i}")),
            Symbol::new(format!("a{i}")),
        ));
    }
    LagrangianSystem::from_lagrangian(Expr::add(terms), coords, Symbol::new("t")).unwrap()
}
