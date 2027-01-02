//! End-to-end exact certificates, exceptional fibers and scaling checks.

use super::*;
use crate::parse_expr;
use num_traits::Zero;

fn f(source: &str) -> F {
    F::from_expr_algebraic(&parse_expr(source).unwrap()).unwrap()
}

fn q(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

fn model<const N: usize>(a: &[[&str; N]], b: &[&str], c: [&str; N]) -> ParametricLp {
    ParametricLp::new(
        a.iter().map(|row| row.map(f).to_vec()).collect(),
        b.iter().map(|s| f(s)).collect(),
        c.map(f).to_vec(),
    )
}

fn solve(p: &ParametricLp) -> Vec<ParametricLpChamber> {
    solve_parametric_lp(
        p,
        &Symbol::new("t"),
        ParametricLpDomain::default(),
        ParametricLpLimits::default(),
    )
    .unwrap()
    .chambers
}

fn optimal(chamber: &ParametricLpChamber) -> &ParametricBasisCertificate {
    let ParametricLpOutcome::Optimal(cert) = &chamber.outcome else {
        panic!("expected optimum: {chamber:?}")
    };
    cert
}

fn at(cell: &ParametricLpChamber, n: i64) {
    assert!(cell.is_point);
    for bound in [&cell.lower, &cell.upper] {
        assert!(
            bound
                .as_ref()
                .unwrap()
                .compare_rational_with_limits(&q(n), RealAlgebraicLimits::default())
                .unwrap()
                .is_eq()
        );
    }
}

#[test]
fn objective_envelope_changes_basis_twice() {
    let lp = model(&[["1", "1", "1"]], &["1"], ["-t", "1", "t"]);
    let cells = solve(&lp);
    assert_eq!(cells.len(), 5);
    at(&cells[1], -1);
    at(&cells[3], 1);
    for (i, cost) in lp.objective.iter().enumerate() {
        let cert = optimal(&cells[i * 2]);
        assert_eq!(cert.basis, [i]);
        assert_eq!(cert.primal[i], F::one());
        assert_eq!(&cert.objective, cost);
        assert_eq!(&cert.dual[0], cost);
    }
}

#[test]
fn rhs_switch_and_degenerate_support_are_not_skipped() {
    // max x, x+s=t, x+w=1. The left tail is impossible; x=min(t,1) elsewhere.
    let cells = solve(&model(
        &[["1", "1", "0"], ["1", "0", "1"]],
        &["t", "1"],
        ["1", "0", "0"],
    ));
    assert_eq!(cells.len(), 5);
    assert!(matches!(
        cells[0].outcome,
        ParametricLpOutcome::Infeasible { .. }
    ));
    at(&cells[1], 0);
    at(&cells[3], 1);
    assert_eq!(optimal(&cells[2]).objective, f("t"));
    assert_eq!(optimal(&cells[4]).objective, F::one());
    assert_eq!(optimal(&cells[3]).basis.len(), 2);
}

#[test]
fn a_matrix_pivot_through_zero_changes_all_three_statuses() {
    let lp = model(&[["t", "1"]], &["1"], ["1", "0"]);
    let cells = solve(&lp);
    assert_eq!(cells.len(), 3);
    at(&cells[1], 0);
    for chamber in &cells[..2] {
        let ParametricLpOutcome::Unbounded {
            feasible_point,
            improving_ray,
        } = &chamber.outcome
        else {
            panic!("expected improving ray")
        };
        assert_eq!(feasible_point, &[F::zero(), F::one()]);
        assert_eq!(improving_ray, &[F::one(), f("-t")]);
    }
    let cert = optimal(&cells[2]);
    assert_eq!(cert.objective, f("t^-1"));
    assert_eq!(cert.reduced_costs, [F::zero(), f("-t^-1")]);
    let mixed = solve(&model(&[["1", "0"]], &["t"], ["1", "t-1"]));
    assert_eq!(mixed.len(), 5);
    assert!(matches!(
        mixed[0].outcome,
        ParametricLpOutcome::Infeasible { .. }
    ));
    assert_eq!(optimal(&mixed[2]).objective, f("t"));
    assert!(matches!(
        mixed[4].outcome,
        ParametricLpOutcome::Unbounded { .. }
    ));
}

#[test]
fn dependent_equations_have_a_single_feasible_fiber() {
    let lp = model(&[["1"], ["t"]], &["1", "2"], ["3"]);
    let cells = solve(&lp);
    assert_eq!(cells.len(), 3);
    at(&cells[1], 2);
    let cert = optimal(&cells[1]);
    assert_eq!(cert.objective, f("3"));
    assert_eq!(cert.rows.len(), 1);
    for (index, sample) in [(0, 1), (2, 3)] {
        let ParametricLpOutcome::Infeasible { multipliers: y } = &cells[index].outcome else {
            panic!("expected Farkas ray")
        };
        assert!(y[0].add(&f("t").mul(&y[1]).unwrap()).unwrap().is_zero());
        let value = y[0].add(&f("2").mul(&y[1]).unwrap()).unwrap();
        assert!(
            value
                .evaluate(&std::collections::HashMap::from([(
                    Symbol::new("t"),
                    q(sample)
                )]))
                .unwrap()
                < BigRational::zero()
        );
    }
}

#[test]
fn simplex_basis_lifts_over_redundant_equations_in_original_coordinates() {
    use super::super::linear_program::StandardFormLinearProgram;

    let sample = StandardFormLinearProgram::new(
        vec![vec![q(1), q(1)], vec![q(2), q(2)]],
        vec![q(1), q(2)],
        vec![q(2), q(1)],
    )
    .unwrap();
    let (_, basis) = sample
        .solve_with_basis_info(None, LinearProgramLimits::default())
        .unwrap();
    assert_eq!(basis, [0]);
    let lp = model(&[["1", "1"], ["2", "2"]], &["1", "2"], ["t", "1"]);
    let domain = RealFormula::atom(f("t-1").to_polynomial().unwrap(), RelationOp::Ge);
    let cert = certify_parametric_basis(&lp, &basis, Some(&domain), ParametricLpLimits::default())
        .unwrap();
    assert_eq!(cert.certified, Some(true));
    assert_eq!(cert.rows, [0]);
    assert_eq!(cert.primal, [F::one(), F::zero()]);
    assert_eq!(cert.dual, [f("t"), F::zero()]);
    assert_eq!(cert.reduced_costs, [F::zero(), f("1-t")]);
    let cells = solve(&lp);
    assert_eq!(cells.len(), 3);
    at(&cells[1], 1);
    assert_eq!(optimal(&cells[0]).basis, [1]);
    assert_eq!(optimal(&cells[2]).basis, basis);
    assert_eq!(optimal(&cells[2]).dual, cert.dual);
}

#[test]
fn dependent_rhs_is_a_condition_not_a_discarded_equation() {
    let mut lp = model(&[["1"], ["t"]], &["1", "2"], ["3"]);
    let wall = RealFormula::atom(f("t-2").to_polynomial().unwrap(), RelationOp::Eq);
    let check = |lp: &ParametricLp, domain: Option<&RealFormula>| {
        certify_parametric_basis(lp, &[0], domain, ParametricLpLimits::default())
            .unwrap()
            .certified
    };
    assert_eq!(check(&lp, None), None);
    assert_eq!(check(&lp, Some(&wall)), Some(true));
    assert_eq!(check(&lp, Some(&!wall.clone())), Some(false));
    lp.matrix[1][0] = f("3");
    assert_eq!(check(&lp, None), Some(false));
    assert_eq!(check(&lp, Some(&wall)), Some(false));
    let cells = solve(&lp);
    assert_eq!(cells.len(), 1);
    let ParametricLpOutcome::Infeasible { multipliers } = &cells[0].outcome else {
        panic!("expected a Farkas certificate");
    };
    let price = basis::column_dot(&lp, 0, multipliers).unwrap();
    let value = basis::dot(&lp.rhs, multipliers).unwrap();
    assert!(price.as_rational().unwrap() >= q(0));
    assert!(value.as_rational().unwrap() < q(0));
}

#[test]
fn symbolic_rank_deficient_bases_scale_and_retain_singular_fibers() {
    let limits = ParametricLpLimits::default();
    let domain = RealFormula::atom(f("t").to_polynomial().unwrap(), RelationOp::Gt);
    for rank in [1, 4, 12] {
        let mut matrix = vec![vec![F::zero(); rank]; rank];
        for (i, row) in matrix.iter_mut().enumerate() {
            row[i] = f("t");
        }
        // The second equation duplicates the first up to a parameter-dependent factor.
        matrix.insert(1, matrix[0].clone());
        matrix[1][0] = f("t^2");
        let mut rhs = vec![F::one(); rank + 1];
        rhs[1] = f("t");
        let lp = ParametricLp::new(matrix, rhs, vec![f("t"); rank]);
        let columns = (0..rank).rev().collect::<Vec<_>>();
        let cert = certify_parametric_basis(&lp, &columns, Some(&domain), limits).unwrap();
        assert_eq!(cert.certified, Some(true));
        assert_eq!(cert.basis, columns);
        assert_eq!(cert.rows.len(), rank);
        assert!(!cert.rows.contains(&1));
        assert_eq!(cert.primal, vec![f("t^-1"); rank]);
        assert_eq!(cert.dual.len(), rank + 1);
        assert_eq!(cert.dual[1], F::zero());
        assert_eq!(cert.objective, f(&rank.to_string()));
        let boundary = RealFormula::atom(f("t").to_polynomial().unwrap(), RelationOp::Eq);
        let cert = certify_parametric_basis(&lp, &columns, Some(&boundary), limits).unwrap();
        assert_eq!(cert.certified, Some(false));
        assert!(certify_parametric_basis(&lp, &columns[1..], None, limits).is_err());
    }
}

#[test]
fn zero_rank_accepts_only_an_empty_basis_and_checks_every_rhs() {
    let mut lp = model(&[["0", "0"]], &["0"], ["-1", "-1"]);
    let domain = RealFormula::atom(f("t").to_polynomial().unwrap(), RelationOp::Ge);
    let cert =
        certify_parametric_basis(&lp, &[], Some(&domain), ParametricLpLimits::default()).unwrap();
    assert_eq!(cert.certified, Some(true));
    assert!(cert.rows.is_empty());
    assert_eq!(cert.dual, [F::zero()]);
    assert_eq!(cert.primal, [F::zero(), F::zero()]);
    assert!(certify_parametric_basis(&lp, &[0], None, ParametricLpLimits::default()).is_err());
    lp.rhs[0] = F::one();
    let cert = certify_parametric_basis(&lp, &[], None, ParametricLpLimits::default()).unwrap();
    assert_eq!(cert.certified, Some(false));
}

#[test]
fn a_rank_drop_isolated_by_the_basis_even_for_a_constant_optimum() {
    let cells = solve(&model(&[["t"]], &["0"], ["-1"]));
    assert_eq!(cells.len(), 3);
    at(&cells[1], 0);
    assert!(optimal(&cells[1]).basis.is_empty());
    for cell in [&cells[0], &cells[2]] {
        let cert = optimal(cell);
        assert_eq!(cert.basis, [0]);
        assert_eq!(cert.determinant, f("t"));
        assert_eq!(cert.certified, Some(true));
        assert_eq!(cert.objective, F::zero());
    }
}

#[test]
fn algebraic_rank_drop_can_be_infeasible_optimal_or_unbounded() {
    // B vanishes at ±sqrt(2). Neither adjacent basis nor generic rank applies.
    for (rhs, cost) in [("1", "1"), ("t^2-2", "-1"), ("t^2-2", "1")] {
        let cells = solve(&model(&[["t^2-2"]], &[rhs], [cost]));
        assert_eq!(cells.len(), 5);
        for index in [1, 3] {
            let cell = &cells[index];
            assert!(cell.is_point);
            let root = cell.lower.as_ref().unwrap();
            assert!(root.exact_rational().is_none());
            assert!(
                root.multiply(root)
                    .unwrap()
                    .equals(&RealAlgebraic::from_rational(q(2)).unwrap())
                    .unwrap()
            );
            match &cell.outcome {
                ParametricLpOutcome::Infeasible { multipliers } => {
                    assert_eq!(rhs, "1");
                    assert_eq!(multipliers, &[f("-1")]);
                }
                ParametricLpOutcome::Optimal(cert) => {
                    assert_eq!(cost, "-1");
                    assert!(cert.basis.is_empty());
                    assert_eq!(cert.objective, F::zero());
                }
                ParametricLpOutcome::Unbounded { improving_ray, .. } => {
                    assert_eq!(rhs, "t^2-2");
                    assert_eq!(cost, "1");
                    assert_eq!(improving_ray, &[F::one()]);
                }
            }
        }
    }
}

#[test]
fn exceptional_fiber_needs_a_genuine_algebraic_pivot() {
    let lp = model(&[["1", "-1"], ["0", "t^2-2"]], &["t", "0"], ["1", "-2"]);
    let cells = solve(&lp);
    let root = cells
        .iter()
        .find(|c| {
            c.is_point
                && c.lower
                    .as_ref()
                    .unwrap()
                    .compare_rational_with_limits(&q(-1), RealAlgebraicLimits::default())
                    .unwrap()
                    .is_lt()
        })
        .unwrap();
    let cert = optimal(root);
    assert_eq!(cert.primal, [F::zero(), f("-t")]);
    assert_eq!(cert.objective, f("2*t"));
    assert_eq!(cert.rows, [0]);
}

#[test]
fn closed_endpoints_and_removable_input_holes_are_disjoint() {
    let original = parse_expr("(t-1)*(t-1)^-1").unwrap();
    let lp = ParametricLp::from_expressions(
        &[vec![original]],
        &[Expr::integer(1)],
        &[parse_expr("(t-2)^-1").unwrap()],
    )
    .unwrap();
    let domain = ParametricLpDomain {
        lower: Some(q(0)),
        upper: Some(q(2)),
        lower_closed: true,
        upper_closed: true,
    };
    let result = solve_parametric_lp(
        &lp,
        &Symbol::new("t"),
        domain,
        ParametricLpLimits::default(),
    )
    .unwrap();
    assert_eq!(result.poles.len(), 2);
    assert_eq!(result.chambers.len(), 3);
    at(&result.chambers[0], 0);
    for cell in &result.chambers[1..] {
        assert!(!cell.is_point);
        assert_eq!(optimal(cell).objective, f("(t-2)^-1"));
    }
}

#[test]
fn no_equations_closed_singletons_and_empty_domains() {
    let lp = model(&[], &[], ["t"]);
    let cells = solve(&lp);
    assert_eq!(cells.len(), 3);
    assert!(matches!(
        cells[2].outcome,
        ParametricLpOutcome::Unbounded { .. }
    ));
    for closed in [true, false] {
        let domain = ParametricLpDomain {
            lower: Some(q(2)),
            upper: Some(q(2)),
            lower_closed: true,
            upper_closed: closed,
        };
        let result = solve_parametric_lp(
            &lp,
            &Symbol::new("t"),
            domain,
            ParametricLpLimits::default(),
        )
        .unwrap();
        assert_eq!(result.chambers.len(), usize::from(closed));
        if closed {
            at(&result.chambers[0], 2);
        }
    }
}

#[test]
fn sign_sweep_agrees_with_general_qe_at_shared_roots_poles_and_open_ends() {
    let atom = |s: &str, op| RealFormula::atom(f(s).to_polynomial().unwrap(), op);
    let positive = atom("t", RelationOp::Gt);
    let wall = atom("t^2-2", RelationOp::Eq);
    let domain = atom("t-1", RelationOp::Ge) & atom("t-2", RelationOp::Le);
    let limits = ParametricLpLimits::default();
    for (test, relation, domain, expected) in [
        ("(t^2-2)^2", RelationOp::Ge, domain.clone(), true),
        ("(t^2-2)^2", RelationOp::Gt, domain.clone(), false),
        (
            "(t^2-2)^-1",
            RelationOp::Ne,
            domain.clone() & !wall.clone(),
            true,
        ),
        ("(t^2-2)^-1", RelationOp::Ne, domain.clone(), false),
        (
            "(t^2-2)*(t+3)",
            RelationOp::Eq,
            wall.clone() & positive.clone(),
            true,
        ),
        ("(t-1)*(t-2)", RelationOp::Le, domain.clone() | wall, false),
        ("(t^2-2)*(t^2-3)", RelationOp::Ge, domain, false),
        ("t^2+1", RelationOp::Gt, !positive, true),
        (
            "t",
            RelationOp::Ge,
            RealFormula::exists(Symbol::new("s"), atom("s^2-t", RelationOp::Eq)),
            true,
        ),
    ] {
        let tests = [(f(test), relation)];
        let direct = basis::decide(&tests, &domain, limits).unwrap();
        assert_eq!(direct, expected, "{test}");
        assert_eq!(
            direct,
            basis::decide_by_qe(&tests, &domain, limits).unwrap()
        );
    }
}

#[test]
fn wide_basis_certification_tracks_all_prices_and_boundary_poles() {
    let domain = RealFormula::atom(f("h-1").to_polynomial().unwrap(), RelationOp::Ge);
    for width in [17, 34, 68, 136] {
        let mut costs = vec![F::zero()];
        costs.extend((1..width).map(|k| f(&format!("-({k}*h-1)^2*(h+{k})^-1"))));
        let mut problem = ParametricLp::new(vec![vec![F::one(); width]], vec![F::one()], costs);
        let check = |problem: &ParametricLp| {
            certify_parametric_basis(problem, &[0], Some(&domain), ParametricLpLimits::default())
                .unwrap()
                .certified
        };
        assert_eq!(check(&problem), Some(true));
        problem.objective[width - 1] = f("-(h-1)^-1");
        assert_eq!(check(&problem), Some(false));
    }
}

#[test]
fn two_parameter_certificate_proves_the_domain_not_just_one_sample() {
    let lp = model(&[["d", "1"]], &["n"], ["1", "0"]);
    let positive_d = RealFormula::atom(f("d-3").to_polynomial().unwrap(), RelationOp::Ge);
    let positive_n = RealFormula::atom(f("n-2").to_polynomial().unwrap(), RelationOp::Ge);
    let domain = positive_d.clone() & positive_n;
    let certify = |domain| {
        certify_parametric_basis(&lp, &[0], domain, ParametricLpLimits::default()).unwrap()
    };
    let cert = certify(Some(&domain));
    assert_eq!(cert.determinant, f("d"));
    assert_eq!(cert.primal, [f("n*d^-1"), F::zero()]);
    assert_eq!(cert.dual, [f("d^-1")]);
    assert_eq!(cert.reduced_costs, [F::zero(), f("-d^-1")]);
    assert_eq!(cert.certified, Some(true));
    assert_eq!(certify(Some(&positive_d)).certified, Some(false));
    assert_eq!(certify(None).certified, None);
}

#[test]
fn negative_denominators_and_hidden_poles_survive_domain_certification() {
    // The second column has a pole at 0 although its reduced cost cancels.
    let lp = model(&[["1", "t^-1"]], &["-t^-1"], ["1", "t^-1"]);
    let domain = |op| RealFormula::atom(f("t").to_polynomial().unwrap(), op);
    for (op, expected) in [
        (RelationOp::Lt, true),
        (RelationOp::Le, false),
        (RelationOp::Gt, false),
    ] {
        let cert =
            certify_parametric_basis(&lp, &[0], Some(&domain(op)), ParametricLpLimits::default())
                .unwrap();
        assert_eq!(cert.certified, Some(expected));
        assert!(cert.reduced_costs.iter().all(F::is_zero));
    }
}

#[test]
fn chamber_endpoints_keep_the_parameter_on_rational_and_algebraic_walls() {
    for name in ["D", "h"] {
        let parameter = Symbol::new(name);
        let problem = model(&[["1", "1"]], &["1"], [&format!("{name}^2-2"), "0"]);
        let domain = ParametricLpDomain {
            lower: Some(q(-2)),
            upper: Some(q(2)),
            lower_closed: true,
            upper_closed: true,
        };
        let result =
            solve_parametric_lp(&problem, &parameter, domain, ParametricLpLimits::default())
                .unwrap();
        assert_eq!(result.chambers.len(), 7);
        for chamber in &result.chambers {
            for endpoint in [&chamber.lower, &chamber.upper] {
                let value = endpoint.as_ref().unwrap();
                assert_eq!(
                    value.defining_polynomial().variables(),
                    std::slice::from_ref(&parameter)
                );
                value.verify_certificate().unwrap();
            }
        }
    }
}

#[test]
fn algebraic_input_poles_and_rational_endpoints_are_never_conflated() {
    let lp = model(&[["1"]], &["1"], ["(t^2-2)^-1"]);
    let domain = ParametricLpDomain {
        lower: Some(q(-2)),
        upper: Some(q(2)),
        lower_closed: true,
        upper_closed: true,
    };
    let result = solve_parametric_lp(
        &lp,
        &Symbol::new("t"),
        domain,
        ParametricLpLimits::default(),
    )
    .unwrap();
    assert_eq!(result.poles.len(), 2);
    assert_eq!(result.chambers.len(), 5);
    at(&result.chambers[0], -2);
    at(&result.chambers[4], 2);
    for (i, pole) in result.poles.iter().enumerate() {
        let left = &result.chambers[i + 1];
        let right = &result.chambers[i + 2];
        assert!(!left.is_point && !right.is_point);
        assert!(left.upper.as_ref().unwrap().equals(pole).unwrap());
        assert!(right.lower.as_ref().unwrap().equals(pole).unwrap());
    }
}

#[test]
fn chamber_sweep_propagates_cancellation_and_custom_limits() {
    const LIMITS: ParametricLpLimits = ParametricLpLimits::unbounded();
    let problem = model(&[["t^2", "1"]], &["1"], ["1", "0"]);
    let run = |limits| {
        solve_parametric_lp(
            &problem,
            &Symbol::new("t"),
            ParametricLpDomain::default(),
            limits,
        )
    };
    let token = crate::CancellationToken::new();
    token.cancel();
    assert!(
        matches!(crate::with_cancellation(&token, || run(LIMITS)), Err(ParametricLpError::Cancelled(reason)) if reason.is_requested())
    );
    assert!(matches!(
        run(LIMITS.with_max_chambers(2)),
        Err(ParametricLpError::Limit("chambers"))
    ));
    assert_eq!(run(LIMITS).unwrap().chambers.len(), 3);
}

#[test]
fn bad_dimensions_bases_parameters_and_limits_fail_explicitly() {
    let lp = model(&[["t^2", "1"]], &["1"], ["1", "0"]);
    let defaults = ParametricLpLimits::default();
    let run = |p: &ParametricLp, limits| {
        solve_parametric_lp(p, &Symbol::new("t"), ParametricLpDomain::default(), limits)
    };
    for limits in [
        defaults.with_max_chambers(2),
        defaults.with_max_constraints(0),
        defaults.with_max_variables(1),
        defaults.with_max_polynomial_degree(1),
        defaults.with_max_coefficient_bits(0),
        defaults.with_lp_limits(defaults.lp_limits.with_max_pivots(0)),
    ] {
        assert!(run(&lp, limits).is_err(), "{limits:?}");
    }
    assert!(run(&model(&[["s"]], &["1"], ["1"]), defaults).is_err());
    assert!(run(&model(&[["1"]], &[], ["1"]), defaults).is_err());
    let singular = model(&[["1", "t"], ["2", "2*t"]], &["1", "2"], ["1", "0"]);
    for basis in [&[0, 0][..], &[0, 2], &[], &[0, 1]] {
        assert!(certify_parametric_basis(&singular, basis, None, defaults).is_err());
    }
}

#[test]
fn wide_sparse_spectral_grids_lift_without_basis_enumeration() {
    // One support covers t>0 even above the former 512-column limit.
    for n in [64, 128, 256, 512, 1_024] {
        let m = 8;
        let mut matrix = vec![vec![F::zero(); n]; m];
        let mut costs = vec![F::one(); n];
        for j in 0..n {
            matrix[j % m][j] = F::one();
            if j >= m {
                costs[j] = f("-t");
            }
        }
        let problem = ParametricLp::new(matrix, vec![f("1+t"); m], costs);
        let domain = ParametricLpDomain {
            lower: Some(q(0)),
            ..Default::default()
        };
        let solution = solve_parametric_lp(
            &problem,
            &Symbol::new("t"),
            domain,
            ParametricLpLimits::default().with_max_chambers(1),
        )
        .unwrap();
        assert_eq!(solution.chambers.len(), 1);
        let cert = optimal(&solution.chambers[0]);
        assert_eq!(cert.objective, f("8+8*t"));
        assert_eq!(cert.reduced_costs[n - 1], f("-1-t"));
    }
}

#[test]
fn rank_one_exchanges_match_fresh_symbolic_minors() {
    let lp = model(
        &[["1", "0", "t", "2"], ["0", "1", "1", "-1"]],
        &["2", "1"],
        ["1", "-2", "t", "3"],
    );
    let limits = ParametricLpLimits::unbounded();
    let mut columns = vec![0, 1];
    let fresh = |cols: &[usize]| basis::Minor::new(&lp, vec![1, 0], cols.to_vec(), limits).unwrap();
    let mut minor = fresh(&columns);
    for (k, j) in [(0, 2), (1, 3), (0, 0), (1, 1), (0, 2)] {
        let d = minor.direction(&lp, j).unwrap();
        minor = minor.exchange(k, j, &d, limits).unwrap();
        columns[k] = j;
        let reference = fresh(&columns);
        assert_eq!(
            minor.dual(&lp.objective, 2).unwrap(),
            reference.dual(&lp.objective, 2).unwrap()
        );
        for i in 0..lp.objective.len() {
            assert_eq!(
                minor.direction(&lp, i).unwrap(),
                reference.direction(&lp, i).unwrap()
            );
        }
    }
    let cert = minor.certificate(&lp, limits).unwrap();
    let expected = fresh(&columns).certificate(&lp, limits).unwrap();
    assert_eq!(cert.determinant, expected.determinant);
    assert_eq!(cert.primal, expected.primal);
    assert_eq!(cert.reduced_costs, expected.reduced_costs);
}

#[test]
fn artificial_downdate_preserves_cofactor_sign_after_permutation() {
    let limits = ParametricLpLimits::unbounded();
    for sign in ["1", "-1"] {
        let lp = model(
            &[["t", "1", "0"], ["2", "0", sign]],
            &["1", "2"],
            ["1", "-1", "-1"],
        );
        for (k, columns) in [(0, vec![2, 0]), (1, vec![0, 2])] {
            let minor = basis::Minor::new(&lp, vec![0, 1], columns, limits).unwrap();
            let cert = minor
                .drop_artificial(k, 1)
                .unwrap()
                .certificate(&lp, limits)
                .unwrap();
            assert_eq!(cert.rows, [0]);
            assert_eq!(cert.determinant, f("t"));
            assert_eq!(cert.primal[0], f("t^-1"));
        }
    }
}

#[test]
fn rank_one_updates_check_singular_pivots_growth_and_cancellation() {
    let lp = model(
        &[["1", "0", "t", "1"], ["0", "1", "t^3", "4"]],
        &["1", "1"],
        ["1", "1", "1", "1"],
    );
    let limits = ParametricLpLimits::unbounded();
    let start = || basis::Minor::new(&lp, vec![0, 1], vec![0, 1], limits).unwrap();
    let update = |j, budget| {
        let minor = start();
        let direction = minor.direction(&lp, j).unwrap();
        minor.exchange(0, j, &direction, budget)
    };
    assert!(matches!(
        update(1, limits),
        Err(ParametricLpError::Invalid("identically singular basis"))
    ));
    assert!(matches!(
        update(2, limits.with_max_polynomial_degree(1)),
        Err(ParametricLpError::Limit("polynomial degree"))
    ));
    assert!(matches!(
        update(3, limits.with_max_coefficient_bits(2)),
        Err(ParametricLpError::Limit("coefficient bits"))
    ));
    let minor = start();
    let direction = minor.direction(&lp, 2).unwrap();
    let token = crate::CancellationToken::new();
    token.cancel();
    assert!(matches!(
        crate::with_cancellation(&token, || minor.exchange(0, 2, &direction, limits)),
        Err(ParametricLpError::Cancelled(_))
    ));
}

#[test]
fn algebraic_capacity_chain_uses_linear_row_updates_without_refactorization() {
    // Each activity consumes capacity in two consecutive periods. Slacks
    // enter in phase I, then all activities replace them in phase II.
    let wall = f("t^2-2");
    let root =
        RealAlgebraic::from_isolating_interval(wall.to_polynomial().unwrap(), q(1), q(2)).unwrap();
    for m in [8, 16, 32, 64] {
        let mut matrix = vec![vec![F::zero(); 2 * m]; m + 1];
        for (i, row) in matrix.iter_mut().take(m).enumerate() {
            row[i] = F::one();
            row[m + i] = F::one();
            if i > 0 {
                row[m + i - 1] = F::one();
            }
        }
        let mut rhs = vec![f("2"); m];
        rhs[0] = F::one();
        // The last equation is feasible only at the wall and must be removed.
        rhs.push(wall.clone());
        let mut objective = vec![F::zero(); m];
        objective.resize(2 * m, f("t"));
        let problem = ParametricLp::new(matrix, rhs, objective);
        let mut multipliers = vec![F::zero(); m];
        multipliers.push(F::one().neg());
        let neighbor = ParametricLpOutcome::Infeasible { multipliers };
        basis::FACTORIZATIONS.set(0);
        basis::EXCHANGES.set(0);
        basis::ROW_ADDITIONS.set(0);
        let outcome = algebraic::solve(
            &problem,
            &Symbol::new("t"),
            &root,
            &neighbor,
            ParametricLpLimits::unbounded(),
        )
        .unwrap();
        let ParametricLpOutcome::Optimal(cert) = outcome else {
            panic!("expected a feasible wall")
        };
        assert_eq!(cert.basis, (m..2 * m).collect::<Vec<_>>());
        assert!(cert.primal[..m].iter().all(F::is_zero));
        assert!(cert.primal[m..].iter().all(F::is_one));
        assert_eq!(cert.determinant, F::one());
        assert_eq!(cert.objective, f(&format!("{m}*t")));
        assert_eq!(basis::EXCHANGES.get(), 2 * m);
        assert_eq!(basis::ROW_ADDITIONS.get(), m - 1);
        assert_eq!(basis::FACTORIZATIONS.get(), 0);
    }
}
