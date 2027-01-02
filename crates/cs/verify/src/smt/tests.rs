use num_rational::BigRational;
use symrs::Expr;
use symrs::Polynomial;
use symrs::Symbol;
use symrs::math::RealAlgebraic;
use symrs::math::real_geometry::formula::RealFormula;

use super::*;
use crate::test_support::{n, names, p, pow, sub, v};

#[test]
fn mixed_projection_preserves_open_boundary_and_finite_holes() {
    let limits =
        SmtLimits::unbounded().with_cad_limits(CadLimits::unbounded().with_max_variables(1));
    let x = v("x");
    let y = v("y");
    let mut clauses = vec![
        Formula::expr_eq(&pow(x.clone(), 2), &n(4)).unwrap(),
        Formula::expr_gt(&x, &n(0)).unwrap(),
        Formula::expr_ge(&y, &x).unwrap(),
    ];
    for i in 0..16 {
        let axis = v(&format!("z{i}"));
        clauses.push(Formula::expr_gt(&axis, &n(0)).unwrap());
        clauses.push(Formula::expr_lt(&axis, &x).unwrap());
        // The midpoint and its first bisection are both excluded.
        for hole in [n(1), Expr::rational(3, 2).unwrap()] {
            let plane = p(sub(axis.clone(), hole));
            clauses.push(
                Formula::atom(plane.clone(), RelationOp::Lt) | Formula::atom(plane, RelationOp::Gt),
            );
        }
    }
    let base = Formula::and_all(clauses);
    let closed = base.clone() & Formula::expr_le(&y, &n(2)).unwrap();
    let result = closed.solve_with_limits(limits).unwrap();
    assert!(result.model().unwrap().replay_all(&closed, limits).unwrap());
    let strict = base & Formula::expr_lt(&y, &n(2)).unwrap();
    assert!(strict.solve_with_limits(limits).unwrap().is_unsat());
    // A weak singleton cannot be lifted through a puncture.
    let punctured =
        closed & Formula::expr_ne(&Expr::mul([n(2), y]), &Expr::add([x, n(2)])).unwrap();
    assert!(punctured.solve().unwrap().is_unsat());
}

#[test]
fn mixed_nonparallel_chain_keeps_branch_conflicts_local() {
    for count in [8, 24] {
        let axes: Vec<_> = (0..count).map(|i| v(&format!("r{i}"))).collect();
        let first = &axes[0];
        let last = &axes[count - 1];
        let mut clauses = vec![Formula::expr_ge(first, &n(1)).unwrap()];
        for pair in axes.windows(2) {
            clauses.push(
                Formula::expr_le(&pair[0], &n(0)).unwrap()
                    | Formula::expr_ge(&pair[1], &n(1)).unwrap(),
            );
        }
        let norm = Expr::add([pow(first.clone(), 2), pow(last.clone(), 2)]);
        let chain = Formula::and_all(clauses);
        let closed = chain.clone() & Formula::expr_le(&norm, &n(2)).unwrap();
        let result = closed.solve().unwrap();
        assert!(
            result
                .model()
                .unwrap()
                .replay_all(&closed, SmtLimits::unbounded())
                .unwrap()
        );
        let strict = chain & Formula::expr_lt(&norm, &n(2)).unwrap();
        assert!(strict.solve().unwrap().is_unsat());
    }
}

#[test]
fn mixed_affine_coordinates_scale_and_replay() {
    use RelationOp::{Ge, Gt, Le, Lt};
    // The total connects every coordinate, but only two belong in CAD.
    let limits = SmtLimits::unbounded()
        .with_max_theory_checks(1)
        .with_cad_limits(CadLimits::unbounded().with_max_variables(2));
    for (size, shift, scale, reverse) in [
        (8, 0, false, false),
        (16, 0, false, false),
        (24, 0, false, false),
        (8, 1, false, false),
        (8, 0, true, false),
        (8, 0, false, true),
        (31, -3, true, true),
    ] {
        let axes: Vec<_> = (0..size)
            .map(|i| sub(v(&format!("x{i}")), n(shift)))
            .collect();
        let mut rows = Vec::new();
        for (i, x) in (0_i64..).zip(&axes) {
            let factor = if scale {
                if i % 2 == 0 { i + 2 } else { -(i + 2) }
            } else {
                1
            };
            let plane = p(Expr::mul([
                Expr::rational(factor, if scale { i + 1 } else { 1 }).unwrap(),
                x.clone(),
            ]));
            rows.push(Formula::atom(plane.clone(), Lt) | Formula::atom(plane, Gt));
            rows.push(Formula::atom(p(x.clone()), Ge));
            if i >= 2 {
                rows.push(Formula::atom(p(sub(x.clone(), n(1))), Le));
            }
        }
        let norm = Expr::add(axes[..2].iter().map(|x| pow(x.clone(), 2)));
        rows.push(Formula::expr_le(&norm, &n(4)).unwrap());
        let total = Expr::add(axes);
        for (num, den, sat) in [(3, 4, true), (5, 6, false)] {
            let bound = Expr::rational(size * den + num, den).unwrap();
            let mut clauses = rows.clone();
            clauses.push(Formula::expr_ge(&total, &bound).unwrap());
            if reverse {
                clauses.reverse();
            }
            let formula = Formula::and_all(clauses);
            let result = formula.solve_with_limits(limits).unwrap();
            if sat {
                let model = result.model().unwrap();
                assert!(model.replay_all(&formula, limits).unwrap());
            } else {
                assert!(result.is_unsat());
            }
        }
    }
}

#[test]
fn mixed_disjoint_components_and_affine_conflicts_need_no_cad_cells() {
    let limits = SmtLimits::unbounded()
        .with_max_theory_checks(1)
        .with_cad_limits(
            CadLimits::unbounded()
                .with_max_variables(1)
                .with_max_cells(0),
        );
    let mut clauses: Vec<_> = (2..12)
        .map(|i| Formula::expr_eq(&pow(v(&format!("r{i}")), 2), &n(i)).unwrap())
        .collect();
    let affine: Vec<_> = (0..28).map(|i| v(&format!("s{i}"))).collect();
    clauses.extend(affine.iter().map(|x| Formula::expr_ge(x, &n(1)).unwrap()));
    let total = Expr::add(affine);
    clauses.push(Formula::expr_eq(&total, &n(30)).unwrap());
    let formula = Formula::and_all(clauses);
    let result = formula.solve_with_limits(limits).unwrap();
    assert!(
        result
            .model()
            .unwrap()
            .replay_all(&formula, limits)
            .unwrap()
    );

    // Both rows are needed for the affine contradiction, despite a coupled quartic.
    let x = v("x");
    let y = v("y");
    let conflict = Formula::and_all([
        Formula::expr_eq(&pow(x.clone(), 4), &n(2)).unwrap(),
        Formula::expr_gt(&x, &y).unwrap(),
        Formula::expr_ge(&y, &Expr::add([x, n(1)])).unwrap(),
    ]);
    assert!(conflict.solve_with_limits(limits).unwrap().is_unsat());
}

#[test]
fn mixed_affine_lifting_respects_irrational_boundaries_and_strict_faces() {
    let limits =
        SmtLimits::unbounded().with_cad_limits(CadLimits::unbounded().with_max_variables(1));
    let [x, y, z] = [v("x"), v("y"), v("z")];
    let xy = Expr::add([x.clone(), y.clone()]);
    let base = Formula::and_all([
        Formula::expr_eq(&pow(x.clone(), 2), &n(2)).unwrap(),
        Formula::expr_gt(&x, &n(0)).unwrap(),
        Formula::expr_eq(&y, &Expr::mul([n(3), x])).unwrap(),
        Formula::expr_gt(&z, &xy).unwrap(),
        Formula::expr_ge(&z, &n(0)).unwrap(),
        Formula::expr_lt(&z, &n(6)).unwrap(),
    ]);
    let result = base.solve_with_limits(limits).unwrap();
    assert!(result.model().unwrap().replay_all(&base, limits).unwrap());
    let strict = base & Formula::expr_le(&z, &xy).unwrap();
    assert!(strict.solve_with_limits(limits).unwrap().is_unsat());
}

#[test]
fn dead_mixed_branches_do_not_reach_theory_or_drop_assignments() {
    let y = p(sub(v("y"), n(3)));
    let reversed = p(Expr::mul([n(-5), sub(v("y"), n(3))]));
    let tautology = Formula::atom(y, RelationOp::Ge) | Formula::atom(reversed, RelationOp::Gt);
    let nonlinear = Formula::expr_eq(&pow(v("z"), 4), &n(2)).unwrap();
    let formula = tautology | (nonlinear & Formula::Prop("unused".into()));
    let limits = SmtLimits::unbounded().with_max_theory_checks(0);
    for backend in BACKENDS {
        let result = SmtSolver::new(limits)
            .with_backend(backend)
            .solve(&formula)
            .unwrap();
        let model = result.model().unwrap();
        assert_eq!(model.real_assignments().len(), 2);
        assert!(model.replay_all(&formula, limits).unwrap());
    }
}

#[test]
fn affine_sign_disjunctions_scale_and_replay() {
    for size in [10, 25, 40] {
        for shifted in [false, true] {
            let coordinates: Vec<_> = (0..size)
                .map(|i| {
                    let y = v(&format!("y{i}"));
                    if shifted { sub(y, n(i - 17)) } else { y }
                })
                .collect();
            let total = p(sub(Expr::add(coordinates.clone()), n(size)));
            let rest = p(sub(Expr::add(coordinates[1..].to_vec()), n(size - 2)));
            let mut rows = vec![Formula::atom(total.clone(), RelationOp::Eq)];
            for y in coordinates {
                let lower = Formula::atom(p(y.clone()), RelationOp::Ge);
                rows.push(lower.clone());
                rows.push(Formula::atom(p(sub(y.clone(), n(2))), RelationOp::Le));
                let negative = if shifted {
                    rows.push(lower);
                    Formula::atom(
                        p(Expr::mul([Expr::rational(-3, 2).unwrap(), y.clone()])),
                        RelationOp::Gt,
                    )
                } else {
                    Formula::atom(p(y.clone()), RelationOp::Lt)
                };
                rows.push(negative | Formula::atom(p(y), RelationOp::Gt));
            }
            let formula = Formula::and_all(rows);
            let limits = SmtLimits::unbounded().with_max_theory_checks(1);
            let result = formula.solve_with_limits(limits).unwrap();
            assert!(result.model().unwrap().satisfies(&formula, limits).unwrap());
            // The first conflict is local to one plane. The second requires
            // combining the total with the upper bound on the omitted coordinate.
            for bound in [total, rest] {
                let impossible = formula.clone() & Formula::atom(bound, RelationOp::Lt);
                assert!(impossible.solve_with_limits(limits).unwrap().is_unsat());
            }
        }
    }
}

#[test]
fn affine_exclusions_preserve_old_witnesses_and_detect_forced_planes() {
    use RelationOp::{Eq, Ge, Le, Ne};
    let [x, y, z] = [v("x"), v("y"), v("z")];
    let half = Expr::rational(1, 2).unwrap();
    let holes = Formula::and_all([
        Formula::atom(p(sub(x.clone(), half)), Ne),
        Formula::atom(p(x.clone()), Ne),
        Formula::atom(p(y.clone()), Ne),
        Formula::atom(p(sub(x.clone(), y.clone())), Ne),
    ]);
    let limits = SmtLimits::unbounded().with_max_theory_checks(1);
    let result = holes.solve_with_limits(limits).unwrap();
    assert!(result.model().unwrap().satisfies(&holes, limits).unwrap());

    let fixed = Formula::atom(p(sub(x.clone(), z.clone())), Eq)
        & Formula::atom(p(sub(y.clone(), z.clone())), Eq);
    assert!(
        (holes & fixed)
            .solve_with_limits(limits)
            .unwrap()
            .is_unsat()
    );

    let negative = Formula::atom(p(sub(x.clone(), y.clone())), Le)
        & Formula::atom(p(y), Le)
        & Formula::atom(p(x), Ne)
        & Formula::atom(p(z), Ge);
    let result = negative.solve_with_limits(limits).unwrap();
    assert!(
        result
            .model()
            .unwrap()
            .satisfies(&negative, limits)
            .unwrap()
    );
}

#[test]
fn proportional_relations_agree_on_every_sign_and_keep_unconstrained_coordinates() {
    use RelationOp::{Eq, Ge, Gt, Le, Lt, Ne};
    let plane = sub(v("x"), n(2));
    let reversed = p(Expr::mul([n(-2), plane.clone()]));
    let plane = p(plane);
    let limits = SmtLimits::unbounded().with_max_theory_checks(1);
    let ops = [Eq, Ne, Ge, Gt, Le, Lt];
    for a in ops {
        for b in ops {
            let left = Formula::atom(plane.clone(), a);
            let right = Formula::atom(reversed.clone(), b);
            let union = left.clone() | right.clone();
            let intersection = left & right;
            for sign in [-1, 0, 1] {
                let value = Formula::expr_eq(&v("x"), &n(2 + sign)).unwrap();
                let l = a.holds(sign.cmp(&0));
                let r = b.holds(0.cmp(&sign));
                for (test, expected) in [(&union, l || r), (&intersection, l && r)] {
                    let formula = test.clone() & value.clone();
                    assert_eq!(
                        formula.solve_with_limits(limits).unwrap().is_sat(),
                        expected
                    );
                }
            }
        }
    }
    let tautology = Formula::atom(plane, Ge) | Formula::atom(reversed, Gt);
    let result = tautology
        .solve_with_limits(limits.with_max_theory_checks(0))
        .unwrap();
    assert!(
        result
            .model()
            .unwrap()
            .satisfies(&tautology, limits)
            .unwrap()
    );
}

#[test]
fn cancellation_never_turns_into_a_boolean_or_theory_decision() {
    let token = symrs_core::CancellationToken::new();
    let formula = Formula::atom(p(v("x")), RelationOp::Gt);
    let model = Formula::True.solve().unwrap();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        for backend in BACKENDS {
            let solver = SmtSolver::new(SmtLimits::unbounded()).with_backend(backend);
            assert!(
                matches!(solver.solve(&formula), Err(SmtUnknown::Theory(GeometryError::Cancelled(reason))) if reason.is_requested())
            );
            assert!(matches!(
                solver.solve_all(&[]),
                Err(SmtUnknown::Theory(GeometryError::Cancelled(_)))
            ));
            assert!(matches!(
                solver.solve_quantified(&RealFormula::exists("x", RealFormula::True)),
                Err(SmtUnknown::Theory(GeometryError::Cancelled(_)))
            ));
        }
        assert!(matches!(
            model
                .model()
                .unwrap()
                .satisfies(&Formula::True, SmtLimits::default()),
            Err(ModelError::Cancelled(_))
        ));
        assert!(matches!(
            crate::parse_smtlib2("(assert true)"),
            Err(crate::SmtLib2Error::Cancelled(_))
        ));
    });
    assert!(formula.solve().unwrap().is_sat());
}

#[test]
fn deep_and_wide_formulas_obey_only_the_configured_node_budget() {
    const UNBOUNDED: SmtLimits = SmtLimits::unbounded();
    let deep = (0..256).fold(Formula::Prop("t0".into()), |f, _| Formula::Not(Box::new(f)));
    let formula = Formula::And(vec![deep, Formula::And(vec![Formula::True; 2048])]);
    let small = UNBOUNDED.with_max_formula_nodes(2048);
    assert!(matches!(
        formula.solve_with_limits(small),
        Err(SmtUnknown::FormulaSize)
    ));
    for limits in [SmtLimits::default(), UNBOUNDED] {
        let result = formula.solve_with_limits(limits).unwrap();
        let model = result.model().unwrap();
        assert_eq!(model.proposition("t0"), Some(true));
        assert_eq!(model.proposition_assignments().len(), 1);
        assert!(model.satisfies(&formula, limits).unwrap());
        assert!(matches!(
            model.satisfies(&formula, small),
            Err(ModelError::FormulaSize)
        ));
        let short = Formula::Or(vec![Formula::True, Formula::Prop("missing".into())]);
        assert!(model.satisfies(&short, limits).unwrap());
    }
}

#[test]
fn formula_dsl_flattens_chains_and_returns_an_exact_model() {
    let x = p(v("x"));
    let zero = Polynomial::zero();
    let one = Polynomial::one();
    let eq = SmtFormula::eq(&x, &one);
    let le = SmtFormula::le(&zero, &x);
    let gt = SmtFormula::gt(&x, &zero);
    let conjunction = eq.clone() & le.clone() & gt.clone();
    assert_eq!(
        conjunction,
        Formula::And(vec![eq.clone(), le.clone(), gt.clone()])
    );
    assert_eq!(
        eq.clone() | le | !gt.clone(),
        Formula::Or(vec![
            eq.clone(),
            SmtFormula::le(&zero, &x),
            Formula::Not(Box::new(gt))
        ])
    );
    assert_eq!(!(!eq.clone()), eq);
    assert_eq!(SmtFormula::and_all([]), SmtFormula::True);
    assert_eq!(SmtFormula::or_all([]), SmtFormula::False);

    let result = conjunction.solve().unwrap();
    assert!(result.is_sat());
    let model = result.model().unwrap();
    assert!(model.satisfies(&conjunction, SmtLimits::default()).unwrap());
    let value = model.real(&Symbol::new("x")).unwrap();
    let exact_one = RealAlgebraic::from_rational(BigRational::from_integer(1.into())).unwrap();
    assert!(value.equals(&exact_one).unwrap());
}

#[test]
fn solving_all_requires_a_shared_model_and_preserves_inconclusive_results() {
    let x = v("x");
    let positive = crate::SmtFormula::expr_gt(&x, &n(0)).unwrap();
    let nonpositive = crate::SmtFormula::expr_le(&x, &n(0)).unwrap();
    assert!(positive.solve().unwrap().is_sat());
    assert!(nonpositive.solve().unwrap().is_sat());
    let shared = crate::smt_solve_all(&[positive.clone(), nonpositive]).unwrap();
    assert!(shared.is_unsat());
    assert!(shared.model().is_none());
    assert!(crate::smt_solve_all(&[]).unwrap().is_sat());

    let zero_budget = SmtLimits::new(0, 0, CadLimits::default());
    assert!(matches!(
        positive.solve_with_limits(zero_budget),
        Err(SmtUnknown::FormulaSize)
    ));
    assert!(matches!(
        smt_solve_all_with_limits(std::slice::from_ref(&positive), zero_budget),
        Err(SmtUnknown::FormulaSize)
    ));
    let unknown = solve(&positive, zero_budget);
    assert!(unknown.is_unknown());
    assert!(unknown.model().is_none());
}

#[test]
fn converting_a_real_formula_preserves_relations_and_rejects_quantifiers() {
    let x = v("x");
    let eq = RealFormula::expr_eq(&x, &n(0)).unwrap();
    let gt = RealFormula::expr_gt(&x, &n(0)).unwrap();
    let source = RealFormula::Implies(Box::new(eq | gt.clone()), Box::new(!gt));
    let eq = SmtFormula::expr_eq(&x, &n(0)).unwrap();
    let gt = SmtFormula::expr_gt(&x, &n(0)).unwrap();
    let expected = SmtFormula::implies(eq | gt.clone(), !gt);
    assert_eq!(SmtFormula::try_from(&source).unwrap(), expected);
    assert_eq!(SmtFormula::from_real_formula(&source).unwrap(), expected);

    let quantified = RealFormula::exists(Symbol::new("x"), source);
    let raw = RealFormula::Or(vec![RealFormula::True, quantified]);
    assert_eq!(
        SmtFormula::from_real_formula(&raw),
        Err(GeometryError::QuantifiedFormula)
    );
}

#[test]
fn quantified_search_preserves_free_coordinates_and_ignores_bound_ones() {
    let [x, y] = names(["x", "y"]);
    let square = RealFormula::expr_eq(&pow(v("y"), 2), &v("x")).unwrap();
    let root = RealFormula::expr_eq(&pow(v("x"), 2), &n(2)).unwrap();
    let formula = RealFormula::exists(y.clone(), square) & root;
    let expected = Formula::expr_eq(&pow(v("x"), 2), &n(2)).unwrap()
        & Formula::expr_gt(&v("x"), &n(0)).unwrap();
    let unrestricted =
        RealFormula::exists(y.clone(), RealFormula::expr_eq(&v("y"), &v("x")).unwrap());
    for backend in BACKENDS {
        let solver = SmtSolver::default().with_backend(backend);
        let result = solver.solve_quantified(&formula).unwrap();
        let model = result.model().unwrap();
        assert!(model.satisfies(&expected, SmtLimits::default()).unwrap());
        model.real(&x).unwrap().verify_certificate().unwrap();
        assert!(model.real(&y).is_none());

        let result = solver.solve_quantified(&unrestricted).unwrap();
        let model = result.model().unwrap();
        assert_eq!(model.real_assignments().len(), 1);
        assert!(model.real(&x).is_some());
    }
}

#[test]
fn quantified_search_distinguishes_alternating_prefixes() {
    let greater = RealFormula::expr_gt(&v("y"), &v("x")).unwrap();
    let unbounded = RealFormula::forall("x", RealFormula::exists("y", greater.clone()));
    let maximum = RealFormula::exists("y", RealFormula::forall("x", greater));
    let solver = SmtSolver::default().with_backend(SmtBackend::Calc);
    let result = solver.solve_quantified(&unbounded).unwrap();
    assert_eq!(result.model().unwrap().real_assignments().len(), 0);
    assert!(solver.solve_quantified(&maximum).unwrap().is_unsat());
}

#[test]
fn quantified_search_counts_binder_bodies_and_shares_theory_checks() {
    let positive = RealFormula::expr_gt(&v("x"), &n(0)).unwrap();
    let equal = RealFormula::expr_eq(&v("y"), &v("x")).unwrap();
    let formula = RealFormula::exists("y", equal & positive.clone());
    let solve = |limits| SmtSolver::new(limits).with_backend(SmtBackend::Calc);
    let limits = SmtLimits::unbounded();
    assert!(matches!(
        solve(limits.with_max_formula_nodes(3)).solve_quantified(&formula),
        Err(SmtUnknown::FormulaSize)
    ));
    let one = solve(limits.with_max_theory_checks(1));
    assert!(one.solve_quantified(&positive).unwrap().is_sat());
    assert!(matches!(
        one.solve_quantified(&formula),
        Err(SmtUnknown::TheoryChecks)
    ));
    assert!(
        solve(limits.with_max_theory_checks(2))
            .solve_quantified(&formula)
            .unwrap()
            .is_sat()
    );
}

#[test]
fn calc_learns_only_the_full_signed_cube_and_propagates_resource_limits() {
    let square = pow(v("x"), 2);
    let negative = Formula::expr_lt(&square, &n(0)).unwrap();
    let impossible = negative | Formula::expr_gt(&n(-1), &square).unwrap();
    let solve = |limits| {
        SmtSolver::new(limits)
            .with_backend(SmtBackend::Calc)
            .solve(&impossible)
    };
    let limits = SmtLimits::unbounded();
    // The Boolean disjunction has three distinct satisfying assignments.
    assert!(matches!(
        solve(limits.with_max_theory_checks(2)),
        Err(SmtUnknown::TheoryChecks)
    ));
    assert!(solve(limits.with_max_theory_checks(3)).unwrap().is_unsat());
    for bounded in [
        limits.with_max_calc_cells(0),
        limits.with_cad_limits(CadLimits::unbounded().with_max_cells(0)),
        limits.with_cad_limits(CadLimits::unbounded().with_max_variables(0)),
    ] {
        assert!(matches!(
            solve(bounded),
            Err(SmtUnknown::Theory(GeometryError::ResourceLimit { .. }))
        ));
    }
}

#[test]
fn smt_expression_relations_reject_domain_restrictions() {
    let x = v("x");
    let guarded = Expr::mul([x.clone(), Expr::pow(x, -1).unwrap()]);
    assert!(matches!(
        SmtFormula::expr_eq(&guarded, &n(1)),
        Err(GeometryError::Polynomial(
            symrs::PolynomialError::DomainRestricted
        ))
    ));
}

#[test]
fn circle_and_hyperbola_have_an_exact_irrational_witness() {
    let x = v("x");
    let y = v("y");
    let squared_norm = Expr::add([pow(x.clone(), 2), pow(y.clone(), 2)]);
    let product = Expr::mul([n(2), x.clone(), y]);
    let formula = Formula::And(vec![
        Formula::atom(p(sub(squared_norm, n(1))), RelationOp::Eq),
        Formula::atom(p(sub(product, n(1))), RelationOp::Eq),
        Formula::atom(p(x), RelationOp::Gt),
    ]);
    let limits = SmtLimits::default();
    let result = solve(&formula, limits);
    let SmtResult::Sat(model) = result else {
        panic!("expected SAT: {result:?}");
    };
    assert!(model.satisfies(&formula, limits).unwrap());
    for coordinate in names(["x", "y"]) {
        model
            .real(&coordinate)
            .unwrap()
            .verify_certificate()
            .unwrap();
    }
    let [x, _] = names(["x", "y"]);
    let half = RealAlgebraic::from_rational(BigRational::new(1.into(), 2.into())).unwrap();
    let root = model.real(&x).unwrap();
    assert!(root.multiply(root).unwrap().equals(&half).unwrap());
}

#[test]
fn raw_negative_denominators_fold_the_same_way_in_construction_and_search() {
    use RelationOp::{Eq, Ge, Gt, Le, Lt, Ne};

    let limits = SmtLimits::default().with_max_theory_checks(0);
    for (numerator, positive) in [(1, false), (-1, true)] {
        let mut constant = Polynomial::one();
        *constant.terms.values_mut().next().unwrap() =
            BigRational::new_raw(numerator.into(), (-2).into());
        for (op, truth) in [
            (Gt, positive),
            (Ge, positive),
            (Lt, !positive),
            (Le, !positive),
            (Eq, false),
            (Ne, true),
        ] {
            let folded = Formula::atom(constant.clone(), op);
            assert_eq!(folded, if truth { Formula::True } else { Formula::False });

            // The public enum can bypass the folding constructor.
            let raw = Formula::Atom(constant.clone(), op);
            let result = raw.solve_with_limits(limits).unwrap();
            assert_eq!(result.is_sat(), truth, "{raw:?}");
        }
    }
}

#[test]
fn theory_clauses_cover_both_polarities_without_blocking_unrelated_variables() {
    // Each disjunct is independently impossible; every one must be ruled out.
    let alternatives = (1..=12).map(|i| {
        let positive = Expr::add([pow(v("x"), 2), n(i)]);
        if i % 2 == 0 {
            Formula::atom(p(positive), RelationOp::Lt)
        } else {
            Formula::atom(p(sub(n(0), positive)), RelationOp::Ge)
        }
    });
    let irrelevant = Formula::Prop("a10".into());
    let formula = Formula::or_all(alternatives) & (irrelevant.clone() | !irrelevant);
    let limits = SmtLimits::default().with_max_theory_checks(12);
    let NlsatResult::Unsat(cores) = NlsatSolver::new(limits).solve(&formula).unwrap() else {
        panic!("a positive square plus a positive integer cannot be negative");
    };
    assert_eq!(cores.len(), 12);
    assert!(cores.iter().all(|core| core.constraints().len() == 1));
    assert!(matches!(
        NlsatSolver::new(limits.with_max_theory_checks(11)).solve(&formula),
        Err(SmtUnknown::TheoryChecks)
    ));
}

#[test]
fn mixed_conflict_clauses_preserve_the_feasible_boundary() {
    let x = p(v("x"));
    let zero = Polynomial::zero();
    let one = Polynomial::one();
    let impossible = (Formula::gt(&x, &one) & Formula::le(&x, &zero))
        | (Formula::lt(&x, &zero) & Formula::ge(&x, &one));
    let boundary = Formula::eq(&x, &zero) & Formula::Prop("a0".into());
    for backend in BACKENDS {
        let solver = SmtSolver::default().with_backend(backend);
        assert!(solver.solve(&impossible).unwrap().is_unsat());
        let formula = impossible.clone() | boundary.clone();
        let result = solver.solve(&formula).unwrap();
        let model = result.model().unwrap();
        assert_eq!(model.proposition("a0"), Some(true));
        assert!(model.satisfies(&formula, SmtLimits::default()).unwrap());
    }
}

#[test]
fn nonlinear_conflict_is_learned_without_discarding_other_branches() {
    let squares = p(Expr::add([pow(v("x"), 2), pow(v("y"), 2)]));
    let impossible = Formula::atom(squares, RelationOp::Lt);
    let q = Formula::Prop("a0".into());
    let viable = Formula::atom(p(sub(v("y"), n(2))), RelationOp::Gt);
    let limits = SmtLimits::default();
    assert!(matches!(solve(&impossible, limits), SmtResult::Unsat));
    let formula = Formula::And(vec![
        Formula::Or(vec![impossible.clone(), viable]),
        Formula::Iff(Box::new(q.clone()), Box::new(!impossible)),
        q.clone().implies(Formula::True),
    ]);
    let result = solve(&formula, limits);
    let SmtResult::Sat(model) = result else {
        panic!("{result:?}");
    };
    assert_eq!(model.proposition("a0"), Some(true));
    assert!(model.satisfies(&formula, limits).unwrap());
}

#[test]
fn negated_strict_atom_accepts_the_exact_boundary() {
    let x = p(v("x"));
    let zero = Formula::atom(x.clone(), RelationOp::Eq);
    let nonpositive = !Formula::atom(x.clone(), RelationOp::Gt);
    let formula = Formula::And(vec![zero, nonpositive]);
    let result = solve(&formula, SmtLimits::default());
    let SmtResult::Sat(model) = result else {
        panic!("{result:?}");
    };
    assert!(model.satisfies(&formula, SmtLimits::default()).unwrap());
    assert!(matches!(
        solve(
            &Formula::atom(x, RelationOp::Ge),
            SmtLimits::default().with_max_theory_checks(0)
        ),
        SmtResult::Unknown(SmtUnknown::TheoryChecks)
    ));
    assert!(matches!(
        solve(
            &Formula::False,
            SmtLimits::default().with_max_formula_nodes(0)
        ),
        SmtResult::Unknown(SmtUnknown::FormulaSize)
    ));
    assert!(matches!(
        solve(
            &Formula::True,
            SmtLimits::default().with_max_theory_checks(0)
        ),
        SmtResult::Sat(_)
    ));
}

#[test]
fn strict_vs_nonstrict_nonlinear_boundaries_and_motzkin_unsat() {
    let disk = p(Expr::add([pow(v("x"), 2), pow(v("y"), 2), n(-1)]));
    let x_minus_1 = p(Expr::add([v("x"), n(-1)]));
    let strict_outside = Formula::And(vec![
        Formula::atom(disk.clone(), RelationOp::Le),
        Formula::atom(x_minus_1.clone(), RelationOp::Gt),
    ]);
    assert!(matches!(
        solve(&strict_outside, SmtLimits::default()),
        SmtResult::Unsat
    ));
    let tangent_touch = Formula::And(vec![
        Formula::atom(disk, RelationOp::Le),
        Formula::atom(x_minus_1, RelationOp::Ge),
    ]);
    let SmtResult::Sat(model) = solve(&tangent_touch, SmtLimits::default()) else {
        panic!("expected tangent point (1, 0)");
    };
    assert!(
        model
            .satisfies(&tangent_touch, SmtLimits::default())
            .unwrap()
    );

    // Nonlinear quartic sum of squares is globally nonnegative and touches 0 at (1, 1).
    let quartic = p(Expr::add([
        pow(sub(pow(v("x"), 2), v("y")), 2),
        pow(sub(v("x"), n(1)), 2),
    ]));
    assert!(matches!(
        solve(
            &Formula::atom(quartic.clone(), RelationOp::Lt),
            SmtLimits::default()
        ),
        SmtResult::Unsat
    ));
    let SmtResult::Sat(touch) = solve(
        &Formula::atom(quartic.clone(), RelationOp::Le),
        SmtLimits::default(),
    ) else {
        panic!("expected touch at (1, 1)");
    };
    assert!(
        touch
            .satisfies(
                &Formula::atom(quartic, RelationOp::Eq),
                SmtLimits::default()
            )
            .unwrap()
    );
}

#[test]
fn virtual_substitution_solves_quadratics_before_cad_and_falls_back() {
    let quadratic = Formula::atom(p(sub(pow(v("x"), 2), n(2))), RelationOp::Eq);
    let limited = SmtLimits::default().with_cad_limits(CadLimits::default().with_max_cells(0));
    let result = quadratic
        .solve_with_limits(limited)
        .expect("VS needs no CAD cells");
    let model = result.model().expect("irrational witness");
    assert!(model.satisfies(&quadratic, SmtLimits::default()).unwrap());
    assert!(
        quadratic
            .solve_with_limits(limited.without_virtual_substitution())
            .is_err()
    );

    let quartic = Formula::atom(p(sub(pow(v("x"), 4), n(2))), RelationOp::Eq);
    let result = quartic
        .solve()
        .expect("unsupported quartic falls back to CAD");
    assert!(
        result
            .model()
            .unwrap()
            .satisfies(&quartic, SmtLimits::default())
            .unwrap()
    );
}

#[test]
fn existential_search_uses_brown_order_under_a_cell_budget() {
    let polynomial = p(Expr::add([v("x"), pow(v("y"), 4), pow(v("y"), 2)]));
    let formula = Formula::atom(polynomial, RelationOp::Eq);
    // Eliminating x gives three y-cells, each with a three-cell x-stack.
    let limits = SmtLimits::new(32, 8, CadLimits::default().with_max_cells(12));
    let SmtResult::Sat(model) = solve(&formula, limits) else {
        panic!("expected a witness within the Brown order cell budget");
    };
    assert!(model.satisfies(&formula, limits).unwrap());
}

#[test]
fn independent_eliminants_replay_a_coupled_algebraic_chain() {
    let [x, y, z, w] = [v("x"), v("y"), v("z"), v("w")];
    let formula = Formula::and_all([
        Formula::expr_eq(&pow(x.clone(), 2), &n(2)).unwrap(),
        Formula::expr_gt(&x, &n(0)).unwrap(),
        Formula::expr_eq(&y, &pow(x, 2)).unwrap(),
        Formula::expr_eq(&z, &pow(y, 2)).unwrap(),
        Formula::expr_eq(&w, &pow(z, 2)).unwrap(),
    ]);
    let limits = SmtLimits::default().with_cad_limits(CadLimits::default().with_max_cells(1));
    let result = formula.solve_with_limits(limits).unwrap();
    let model = result.model().unwrap();
    assert!(model.satisfies(&formula, limits).unwrap());
    for (_, value) in model.real_assignments() {
        value.verify_certificate().unwrap();
    }
    assert_eq!(
        model.real(&Symbol::new("w")).unwrap().exact_rational(),
        Some(BigRational::from_integer(16.into()))
    );
}

#[test]
fn separating_quadratic_needs_strictness_and_a_positive_certificate() {
    let ball = Expr::add([pow(v("x"), 2), pow(v("y"), 2), pow(v("z"), 2)]);
    let plane = Expr::add([v("x"), v("y"), v("z")]);
    let inside = Formula::expr_le(&ball, &n(3)).unwrap();
    let outside = Formula::expr_lt(&n(3), &plane).unwrap();
    let limits = SmtLimits::default().with_cad_limits(CadLimits::default().with_max_cells(1));
    let strict = outside & inside.clone();
    assert!(strict.solve_with_limits(limits).unwrap().is_unsat());
    let closed = Formula::expr_ge(&plane, &n(3)).unwrap();
    let overlap = Formula::expr_gt(&plane, &n(2)).unwrap();
    for formula in [closed & inside.clone(), overlap & inside] {
        let result = formula.solve().unwrap();
        let model = result.model().unwrap();
        assert!(model.satisfies(&formula, SmtLimits::default()).unwrap());
    }
}
