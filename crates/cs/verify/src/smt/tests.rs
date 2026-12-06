use num_rational::BigRational;
use symrs::Expr;
use symrs::Polynomial;
use symrs::Symbol;
use symrs::math::RealAlgebraic;
use symrs::math::real_geometry::formula::RealFormula;

use super::*;
use crate::test_support::{n, names, p, pow, sub, v};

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
fn smt_expression_relations_reject_domain_restrictions() {
    let x = v("x");
    let guarded = Expr::pow(x, 0).unwrap();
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
