use num_rational::BigRational;
use symrs::math::RealAlgebraic;
use symrs::math::real_geometry::{CadLimits, GeometryError, GeometryResource};
use symrs::{Expr, Symbol};

use crate::smt::{Formula, Model, RelationOp};
use crate::test_support::{n, pow, sub, v};
use crate::{NlsatLimits, NlsatResult, NlsatSolver, SmtBackend, SmtLimits, SmtSolver, SmtUnknown};

#[test]
fn three_variable_nested_radicals_have_an_exact_model() {
    let (a, b, c) = (v("a"), v("b"), v("c"));
    let formulas = [
        Formula::expr_eq(&pow(a.clone(), 2), &n(2)).unwrap(),
        Formula::expr_gt(&a, &n(0)).unwrap(),
        Formula::expr_eq(&pow(b.clone(), 2), &a).unwrap(),
        Formula::expr_gt(&b, &n(0)).unwrap(),
        Formula::expr_eq(&c, &Expr::mul([a, b])).unwrap(),
    ];
    let NlsatResult::Sat(model) = NlsatSolver::default().solve_all(&formulas).unwrap() else {
        panic!("expected a witness for nested positive radicals");
    };
    check_exact(&model, &formulas, &["a", "b", "c"]);
    let b = model.real(&Symbol::new("b")).unwrap();
    assert!(!b.equals(&rational(1)).unwrap());
    assert!(
        b.multiply(b)
            .unwrap()
            .equals(model.real(&Symbol::new("a")).unwrap())
            .unwrap()
    );
}

#[test]
fn three_variable_conflict_tracks_degree_drop_and_nullification() {
    let (a, b, c) = (v("a"), v("b"), v("c"));
    let formulas = [
        Formula::expr_eq(&a, &n(0)).unwrap(),
        Formula::expr_eq(&b, &n(2)).unwrap(),
        Formula::expr_ne(&Expr::mul([a.clone(), pow(c, 2)]), &n(0)).unwrap(),
    ];
    let NlsatResult::Unsat(clauses) = NlsatSolver::default().solve_all(&formulas).unwrap() else {
        panic!("a nullified polynomial cannot be nonzero");
    };
    assert_eq!(clauses.len(), 1);
    assert_eq!(clauses[0].constraints().len(), 2);
    assert!(clauses[0].skipped_stages() >= 1);
}

#[test]
fn four_variable_common_root_section_is_not_lost_by_projection() {
    let (a, b, c, d) = (v("a"), v("b"), v("c"), v("d"));
    let equations = [
        Formula::expr_eq(&b, &n(2)).unwrap(),
        Formula::expr_eq(&c, &n(3)).unwrap(),
        Formula::expr_eq(&Expr::mul([d.clone(), sub(d.clone(), n(1))]), &n(0)).unwrap(),
        Formula::expr_eq(&Expr::mul([d.clone(), sub(d.clone(), a)]), &n(0)).unwrap(),
        Formula::expr_gt(&d, &n(0)).unwrap(),
    ];
    let guard = Formula::Prop("common-root".into());
    let impossible = Formula::expr_lt(&pow(d, 2), &n(0)).unwrap();
    let formula = guard.clone().implies(Formula::and_all(equations.clone())) & (guard | impossible);
    let limits = SmtLimits::default()
        .with_max_formula_nodes(100)
        .with_max_theory_checks(30)
        .with_cad_limits(CadLimits::default().with_max_cells(0));
    let result = SmtSolver::new(limits)
        .with_backend(SmtBackend::Nlsat)
        .solve(&formula)
        .unwrap();
    let model = result
        .model()
        .expect("only the common nonzero root satisfies the guard");
    check_exact(model, &equations, &["a", "b", "c", "d"]);
    assert!(model.satisfies(&formula, SmtLimits::default()).unwrap());
    assert_eq!(model.proposition("common-root"), Some(true));
    assert!(
        model
            .real(&Symbol::new("a"))
            .unwrap()
            .equals(&rational(1))
            .unwrap()
    );
    assert!(SmtSolver::new(limits).solve(&formula).is_err());
}

#[test]
fn four_variable_conflict_backjumps_over_two_irrelevant_stages() {
    let (a, b, c, d) = (v("a"), v("b"), v("c"), v("d"));
    let positive = Expr::add([pow(a, 2), pow(d, 2), n(1)]);
    let formulas = [
        Formula::expr_eq(&b, &n(0)).unwrap(),
        Formula::expr_eq(&c, &n(0)).unwrap(),
        Formula::expr_le(&positive, &n(0)).unwrap(),
    ];
    let NlsatResult::Unsat(clauses) = NlsatSolver::default().solve_all(&formulas).unwrap() else {
        panic!("a sum of squares plus one is strictly positive");
    };
    assert_eq!(clauses.len(), 1);
    let conflict = &clauses[0];
    assert_eq!(conflict.constraints().len(), 1);
    assert_eq!(
        conflict.constraints()[0].clone().into_parts().1,
        RelationOp::Le
    );
    assert_eq!(conflict.skipped_stages(), 2);
    assert_eq!(conflict.learned_cells(), 2);
}

#[test]
fn exhausted_real_search_budget_does_not_report_unsat() {
    let formula = Formula::expr_eq(&pow(v("x"), 2), &n(2)).unwrap();
    let limits = SmtLimits::default().with_nlsat_limits(
        NlsatLimits::default()
            .with_max_variables(4)
            .with_max_cells(0)
            .with_max_steps(100),
    );
    assert!(matches!(
        NlsatSolver::new(limits).solve(&formula),
        Err(SmtUnknown::Theory(GeometryError::ResourceLimit {
            resource: GeometryResource::Cells,
            limit: 0
        }))
    ));
}

fn check_exact(model: &Model, formulas: &[Formula], variables: &[&str]) {
    for variable in variables {
        model
            .real(&Symbol::new(variable))
            .unwrap()
            .verify_certificate()
            .unwrap();
    }
    for formula in formulas {
        assert!(model.satisfies(formula, SmtLimits::default()).unwrap());
    }
}

fn rational(number: i64) -> RealAlgebraic {
    RealAlgebraic::from_rational(BigRational::from_integer(number.into())).unwrap()
}
