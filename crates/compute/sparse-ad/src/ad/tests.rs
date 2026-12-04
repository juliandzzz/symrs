use super::*;
use crate::coloring::{color_columns, color_rows, star_color_hessian};
use symrs::math::{differentiate, simplify_full};
use symrs_core::DomainCondition;

#[test]
fn rectangular_chain_jacobian_uses_two_colors_and_exact_entries() {
    let (x, vars) = symbols(25);
    let equations = x
        .windows(2)
        .map(|pair| Expr::add([square(&pair[0]), Expr::apply("sin", [pair[1].clone()])]))
        .collect::<Vec<_>>();
    let result = sparse_jacobian(&equations, &vars).unwrap();
    assert_eq!(
        result.pattern(),
        &jacobian_pattern(&equations, &vars).unwrap()
    );
    assert_eq!(result.pattern().rows(), 24);
    assert_eq!(result.pattern().cols(), 25);
    assert_eq!(result.values().len(), 48);
    assert_eq!(color_columns(result.pattern()).unwrap().color_count(), 2);
    assert_matches_entrywise(&result, &equations, &vars);
    assert_eq!(color_rows(result.pattern()).unwrap().color_count(), 2);
    assert_eq!(sparse_jacobian_by_rows(&equations, &vars).unwrap(), result);
}

#[test]
fn nonlinear_tridiagonal_hessian_recovers_bit_exactly_in_three_colors() {
    let (x, vars) = symbols(24);
    let objective = Expr::add(x.windows(2).map(|pair| {
        let u = &pair[0];
        let v = &pair[1];
        Expr::add([
            Expr::pow(u.clone(), 3).unwrap(),
            Expr::mul([square(u), v.clone()]),
            Expr::mul([u.clone(), square(v)]),
        ])
    }));
    let result = sparse_hessian(&objective, &vars).unwrap();
    assert_eq!(result.values().len(), 3 * vars.len() - 2);
    let colors = star_color_hessian(result.pattern()).unwrap();
    assert!(colors.color_count() <= 3);
    let direct_gradient = vars
        .iter()
        .map(|v| differentiate(&objective, v).unwrap())
        .collect::<Vec<_>>();
    assert_matches_entrywise(&result, &direct_gradient, &vars);
    let gradient = Variables::new(vars.len(), &vars)
        .and_then(|v| super::gradient(&objective, &v, &mut WorkBudget::new()))
        .unwrap();
    let packed = compress(
        &gradient,
        result.pattern(),
        &colors,
        &vars,
        &Symbol::new("test_seed"),
        &mut WorkBudget::new(),
    )
    .unwrap();
    let [first, middle, last, ..] = colors.colors() else {
        unreachable!("24 variables")
    };
    assert_eq!(first, last);
    assert_ne!(first, middle);
    assert!(!packed[1][first].singleton);
    let expected_sum = Expr::add([
        differentiate(&direct_gradient[1], &vars[0]).unwrap(),
        differentiate(&direct_gradient[1], &vars[2]).unwrap(),
    ]);
    assert_eq!(packed[1][first].value, expected_sum);
}

#[test]
fn sparse_nlp_has_exact_hessian_and_jacobian_through_star_center() {
    let (x, vars) = symbols(6);
    let center = &x[1];
    let constraints = vec![
        Expr::add([square(&x[0]), x[1].clone()]),
        Expr::add([
            x[1].clone(),
            Expr::apply("sin", [x[3].clone()]),
            x[4].clone(),
        ]),
        Expr::integer(2),
    ];
    let objective = Expr::add(
        (0..x.len())
            .filter(|&i| i != 1 && i != 4)
            .map(|i| Expr::mul([Expr::apply("sin", [center.clone()]), square(&x[i])])),
    );
    let jacobian = sparse_jacobian(&constraints, &vars).unwrap();
    assert_eq!(jacobian.pattern().row_offsets(), &[0, 2, 5, 5]);
    assert_matches_entrywise(&jacobian, &constraints, &vars);
    let hessian = sparse_hessian(&objective, &vars).unwrap();
    assert_eq!(
        star_color_hessian(hessian.pattern()).unwrap().color_count(),
        2
    );
    let gradient = vars
        .iter()
        .map(|v| differentiate(&objective, v).unwrap())
        .collect::<Vec<_>>();
    assert_matches_entrywise(&hessian, &gradient, &vars);
}

#[test]
fn ignores_guard_only_symbols_but_preserves_source_domains_and_seed_collision() {
    let reserved_seed = Expr::symbol("__symrs_sparse_seed_0");
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let expr = Expr::pow(x.clone(), -1)
        .unwrap()
        .with_domain_condition(DomainCondition::predicate(
            "example::independent",
            [reserved_seed.clone(), y.clone()],
        ));
    let vars = [
        x.as_symbol().unwrap().clone(),
        y.as_symbol().unwrap().clone(),
    ];
    let complete = bounded_free_symbols(std::slice::from_ref(&expr)).unwrap();
    assert_eq!(
        complete,
        vars.iter()
            .cloned()
            .chain(reserved_seed.as_symbol().cloned())
            .collect()
    );
    let jac = sparse_jacobian(std::slice::from_ref(&expr), &vars).unwrap();
    assert_eq!(jac.pattern().column_indices(), &[0]);
    assert_matches_entrywise(&jac, std::slice::from_ref(&expr), &vars);
    let hessian = sparse_hessian(&expr, &vars).unwrap();
    assert_eq!(hessian.pattern().column_indices(), &[0]);
    assert_matches_entrywise(
        &hessian,
        &[differentiate(&expr, &vars[0]).unwrap(), Expr::integer(0)],
        &vars,
    );
}

#[test]
fn empty_inputs_and_duplicate_variables_have_explicit_contracts() {
    let (exprs, vars) = symbols(2);
    let no_rows = sparse_jacobian(&[], &vars).unwrap();
    assert_eq!(no_rows.pattern().row_offsets(), &[0]);
    assert_eq!(no_rows.pattern().cols(), 2);
    let no_cols = sparse_jacobian(&exprs, &[]).unwrap();
    assert_eq!(no_cols.pattern().row_offsets(), &[0, 0, 0]);
    assert_eq!(no_cols.pattern().cols(), 0);
    assert!(no_cols.values().is_empty());
    let duplicated = [vars[0].clone(), vars[0].clone()];
    assert_eq!(
        jacobian_pattern(&exprs, &duplicated),
        Err(SparseAdError::DuplicateVariable(vars[0].clone()))
    );
    assert_eq!(
        sparse_hessian(&exprs[0], &duplicated),
        Err(SparseAdError::DuplicateVariable(vars[0].clone()))
    );
    let unknown = Expr::apply("unknown_head", [exprs[0].clone()]);
    assert!(matches!(
        sparse_jacobian(&[unknown], &vars),
        Err(SparseAdError::Differentiation(
            DifferentiationError::UnsupportedFunction { .. }
        ))
    ));
}

#[test]
fn limits_check_guard_depth_and_product_work_before_calculus() {
    let (atoms, vars) = symbols(2_900);
    let deep =
        (0..MAX_EXPRESSION_DEPTH).fold(atoms[0].clone(), |child, _| Expr::apply("opaque", [child]));
    let guarded = atoms[0].with_domain_condition(DomainCondition::NonZero(deep));
    assert_eq!(
        sparse_jacobian(&[guarded], &vars[..1]),
        Err(SparseAdError::ExpressionDepth)
    );
    let wide_product = Expr::mul(atoms);
    assert_eq!(
        sparse_jacobian(&[wide_product], &vars[..1]),
        Err(SparseAdError::Budget(WorkLimit))
    );
}

#[test]
fn structural_analysis_visits_shared_dags_without_expanding_paths() {
    let (atoms, vars) = symbols(1);
    let shared = (0..96).fold(atoms[0].clone(), |node, _| {
        Expr::apply("opaque", [node.clone(), node])
    });
    let pattern = jacobian_pattern(std::slice::from_ref(&shared), &vars).unwrap();
    assert_eq!(pattern.column_indices(), &[0]);

    let deep = (0..32).fold(shared.clone(), |node, _| Expr::apply("opaque", [node]));
    let shared_on_two_paths = Expr::apply("opaque", [deep, shared]);
    assert_eq!(
        jacobian_pattern(&[shared_on_two_paths], &vars),
        Err(SparseAdError::ExpressionDepth)
    );
}

fn symbols(n: usize) -> (Vec<Expr>, Vec<Symbol>) {
    let vars = (0..n)
        .map(|i| Symbol::new(format!("x{i}")))
        .collect::<Vec<_>>();
    let expressions = vars.iter().map(|var| Expr::symbol(var.name())).collect();
    (expressions, vars)
}

fn square(expr: &Expr) -> Expr {
    Expr::pow(expr.clone(), 2).unwrap()
}

fn assert_matches_entrywise(matrix: &SparseMatrix, functions: &[Expr], vars: &[Symbol]) {
    for (row, function) in functions.iter().enumerate() {
        let start = matrix.pattern().row_offsets()[row];
        let columns = matrix.pattern().row(row);
        for (col, var) in vars.iter().enumerate() {
            let expected = simplify_full(&differentiate(function, var).unwrap(), None);
            match columns.binary_search(&col) {
                Ok(offset) => assert_eq!(
                    matrix.values()[start + offset],
                    expected,
                    "entry ({row}, {col})"
                ),
                Err(_) => assert_eq!(
                    expected.as_rational(),
                    Expr::integer(0).as_rational(),
                    "missing ({row}, {col})"
                ),
            }
        }
    }
}
