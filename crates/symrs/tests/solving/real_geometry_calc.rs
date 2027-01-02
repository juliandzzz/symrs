//! Public CAlC contracts: exact models, mixed cells and bounded work.

use num_rational::BigRational;
use symrs::real_geometry::{
    CadLimits, GeometryError, GeometryResource,
    calc::{self, CalcLimits},
    formula::{RealFormula as F, RelationOp, RelationOp::*},
    qe,
};
use symrs::{Expr, Polynomial, RealAlgebraic, Symbol};

#[test]
fn real_geometry_reorders_after_a_guard_and_skips_an_irrelevant_high_degree_fiber() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    // Each x-cell needs just one more sample: y on the left and z on the
    // right. Either fixed suffix would also sample the irrelevant variable.
    let left = atom(x.clone(), Le) & atom(&y * &y + 1, Lt) & atom(&z * y.pow_i64(12).unwrap(), Gt);
    let right = atom(x, Gt) & atom(&z * &z + 1, Lt) & atom(y * z.pow_i64(12).unwrap(), Gt);
    let limits = CalcLimits::default().with_max_cells(6);
    assert!(calc::solve(&(left | right), limits).unwrap().is_none());
}

#[test]
fn real_geometry_hybrid_reduces_an_entire_low_degree_block_without_lifting() {
    let [x, y, a] = ["x", "y", "a"].map(Expr::symbol);
    let strip = atom(&y - &x, Gt) & atom(&a - &y, Gt);
    let body = strip & atom(&x * &x - 1, Eq);
    let formula = F::exists("y", F::exists("x", body));
    let limit = CalcLimits::unbounded().with_max_cells(0);
    let result = qe::eliminate_quantifiers_hybrid(&formula, limit).unwrap();
    for a in -3..=3 {
        assert_eq!(at(&result, &[("a", a)]), a > -1);
    }
    assert!(matches!(
        calc::eliminate_quantifiers(&formula, limit),
        Err(GeometryError::ResourceLimit {
            resource: GeometryResource::Cells,
            limit: 0
        })
    ));
}

#[test]
fn real_geometry_hybrid_projects_a_quintic_after_virtual_substitution() {
    let [x, y, a] = ["x", "y", "a"].map(Expr::symbol);
    let system = atom(&x - &y, Eq) & atom(y.pow_i64(5).unwrap() - a, Eq) & atom(x, Ge);
    let formula = F::exists("x", F::exists("y", system));
    let limits = CalcLimits::unbounded();
    let hybrid = qe::eliminate_quantifiers_hybrid(&formula, limits).unwrap();
    let baseline = formula.eliminate_quantifiers().unwrap();
    for a in -4..=4 {
        let point = [("a", a)];
        assert_eq!(at(&hybrid, &point), a >= 0);
        assert_eq!(at(&baseline, &point), at(&hybrid, &point));
    }
    assert!(matches!(
        qe::eliminate_quantifiers_hybrid(&formula, limits.with_max_cells(0)),
        Err(GeometryError::ResourceLimit {
            resource: GeometryResource::Cells,
            ..
        })
    ));
}

#[test]
fn real_geometry_mixed_parameter_cover_handles_shadowing_and_degree_drop() {
    let [x, a, b] = ["x", "a", "b"].map(Expr::symbol);
    let graph = F::exists("x", atom(&a * x.pow_i64(4).unwrap() - &b, Eq));
    let bound = F::forall("x", atom(&x * &x - &a, Ge));
    let formula = F::Implies(Box::new(atom(x, Ge)), Box::new(graph & !bound));
    let result = calc::eliminate_quantifiers(&formula, CalcLimits::default()).unwrap();
    for x in -1..=1 {
        for a in -2..=2 {
            for b in -2..=2 {
                assert_eq!(
                    at(&result, &[("x", x), ("a", a), ("b", b)]),
                    x < 0 || (a > 0 && b >= 0),
                    "{result}"
                );
            }
        }
    }
}

#[test]
fn real_geometry_limits_and_cancellation_are_not_conflict_proofs() {
    let x = Expr::symbol("x");
    let atom = atom(x.pow_i64(8).unwrap() + 1, Eq);
    let sentence = F::exists("x", atom.clone());
    let limits = CalcLimits::default();
    assert_eq!(calc::decide(&atom, limits), Err(GeometryError::OpenFormula));
    assert!(matches!(
        calc::solve(&sentence, limits),
        Err(GeometryError::QuantifiedFormula)
    ));
    for budget in [
        limits.with_max_cells(0),
        limits.with_max_steps(0),
        limits.with_max_variables(0),
    ] {
        assert!(matches!(
            calc::decide(&sentence, budget),
            Err(GeometryError::ResourceLimit { limit: 0, .. })
        ));
    }
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(matches!(
            calc::solve(&atom, limits),
            Err(GeometryError::Cancelled(_))
        ));
        assert!(matches!(
            qe::eliminate_quantifiers_hybrid(&sentence, limits),
            Err(GeometryError::Cancelled(_))
        ));
    });
}

#[test]
fn real_geometry_sparse_even_powers_need_no_dense_high_degree_isolation() {
    let x = Expr::symbol("x");
    for stride in [8, 128, 4096] {
        let p = x.pow_i64(2 * stride).unwrap() - x.pow_i64(stride).unwrap() + 1;
        let limits = CalcLimits::default().with_max_cells(1).with_max_steps(1024);
        assert!(calc::solve(&atom(p, Le), limits).unwrap().is_none());
    }
}

#[test]
fn real_geometry_a_shared_implicant_avoids_unnecessary_projection() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let shared = atom(&y * &y + 1, Lt);
    let expensive = atom(x.pow_i64(8).unwrap() + y.pow_i64(12).unwrap(), Gt);
    // The two univariate bounds select x first. At x=y=0 both inner
    // conflicts hold, but only the shared one proves both disjuncts false.
    let bounds = atom(x.clone(), Ge) & atom(x - 1, Le);
    let formula = bounds & ((expensive & shared.clone()) | shared);
    let limits = CalcLimits::default()
        .with_cad_limits(CadLimits::default().with_max_sylvester_dimension(0))
        .with_max_cells(2);
    assert!(calc::solve(&formula, limits).unwrap().is_none());
}

fn atom(expr: Expr, op: RelationOp) -> F {
    F::atom(Polynomial::from_expr(&expr).unwrap(), op)
}

fn at(formula: &F, values: &[(&str, i64)]) -> bool {
    let point: Vec<_> = values
        .iter()
        .map(|&(name, n)| {
            (
                Symbol::new(name),
                RealAlgebraic::from_rational(BigRational::from_integer(n.into())).unwrap(),
            )
        })
        .collect();
    formula.evaluate(&point, CadLimits::default()).unwrap()
}
