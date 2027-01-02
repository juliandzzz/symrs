//! Exact feasibility and projection cases, with an opt-in comparison against Lazard CAD.

use std::time::Instant;

use num_rational::BigRational;

use super::{CalcLimits, decide, eliminate_quantifiers, solve};
use crate::math::solving::real_algebraic::RealAlgebraic;
use crate::math::solving::real_geometry::formula::{
    RealFormula as Formula, RelationOp, RelationOp::*,
};
use crate::math::solving::real_geometry::{CadLimits, qe};
use crate::{Expr, Polynomial, Symbol};

#[test]
fn circle_and_ellipse_meet_on_the_diagonal_in_the_first_quadrant() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let circle = atom(&x * &x + &y * &y - 1, Eq);
    let ellipse = atom(3 * &x * &x + &y * &y - 2, Eq);
    let arc = circle & ellipse & atom(x.clone(), Gt) & atom(y.clone(), Gt);

    assert_feasible(&arc, true);
    assert_feasible(&(arc & atom(x - y, Gt)), false);
}

#[test]
fn tangent_disks_share_a_single_boundary_point_but_no_interior() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let left = atom(&x * &x + &y * &y - 1, Le);
    let right = (&x - 2) * (&x - 2) + &y * &y - 1;

    assert_feasible(&(left.clone() & atom(right.clone(), Le)), true);
    assert_feasible(&(left & atom(right, Lt)), false);
}

#[test]
fn twisted_cubic_meets_the_plane_z_equals_x_only_up_to_height_one() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let cubic = atom(&y - &x * &x, Eq) & atom(&z - x.pow_i64(3).unwrap(), Eq);
    let section = cubic & atom(z - x, Eq);

    assert_feasible(&(section.clone() & atom(&y - 1, Ge)), true);
    assert_feasible(&(section & atom(y - 1, Gt)), false);
}

#[test]
fn repeated_factors_leave_an_identically_zero_fiber() {
    let x = Expr::symbol("x") - 1;
    let y = Expr::symbol("y") + 1;
    let fiber = atom(&x * &x * &y * &y, Eq) & atom(y, Ne);

    assert_feasible(&fiber, true);
    assert_feasible(&(fiber & atom(x, Ne)), false);
}

#[test]
fn positive_definiteness_excludes_both_singular_endpoints() {
    let [x, y, a] = ["x", "y", "a"].map(Expr::symbol);
    let positive = atom(&x * &x + a * &x * &y + &y * &y, Gt);
    let origin = atom(x, Eq) & atom(y, Eq);
    let formula = Formula::forall("x", Formula::forall("y", origin | positive));

    assert_projection(&formula, "a", |a| 4 - a * a > 0);
}

#[test]
fn depressed_cubic_middle_root_distinguishes_double_roots() {
    let [x, a] = ["x", "a"].map(Expr::symbol);
    let root = atom(x.pow_i64(3).unwrap() - 3 * &x + a, Eq);
    let turning_points = &x * &x - 1;

    // On [-1, 1] the cubic decreases; its discriminant is 27(4 - a²).
    let has_root =
        |relation| Formula::exists("x", root.clone() & atom(turning_points.clone(), relation));
    let discriminant = |a: i64| 27 * (4 - a * a);
    assert_projection(&has_root(Lt), "a", |a| discriminant(a) > 0);
    assert_projection(&has_root(Le), "a", |a| discriminant(a) >= 0);
    assert_projection(&has_root(Eq), "a", |a| discriminant(a) == 0);
}

#[test]
fn square_root_witness_must_depend_on_the_universal_coordinate() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let root = atom(&y * &y - &x * &x - 1, Eq);
    let dependent = Formula::forall("x", Formula::exists("y", root.clone()));
    let fixed = Formula::exists("y", Formula::forall("x", root));

    for (sentence, expected) in [(dependent, true), (fixed, false)] {
        assert_eq!(
            decide(&sentence, CalcLimits::unbounded()).unwrap(),
            expected
        );
        assert_eq!(sentence.decide().unwrap().is_true(), expected);
    }
}

#[test]
fn every_shifted_square_has_a_real_root_exactly_for_nonnegative_shifts() {
    let [x, y, a] = ["x", "y", "a"].map(Expr::symbol);
    let root = atom(&y * &y - &x * &x - a, Eq);
    let formula = Formula::forall("x", Formula::exists("y", root));

    assert_projection(&formula, "a", |a| a >= 0);
}

#[test]
fn containing_disk_must_reach_both_ends_of_the_major_axis() {
    let [x, y, radius_squared] = ["x", "y", "r"].map(Expr::symbol);
    let ellipse = atom(&x * &x + 4 * &y * &y - 4, Le);
    let disk = atom(&x * &x + &y * &y - radius_squared, Le);
    let formula = Formula::forall("x", Formula::forall("y", !ellipse | disk));

    assert_projection(&formula, "r", |r| r >= 4);
}

#[test]
fn davenport_heintz_composes_two_squarings_using_one_graph_atom() {
    let [a, z, u, v] = ["a", "z", "u", "v"].map(Expr::symbol);
    let first = atom(&u - a, Eq) & atom(&v - &z, Eq);
    let second = atom(&u - z, Eq) & atom(&v - 1, Eq);
    let graph = atom(v - &u * &u, Eq);
    let both = Formula::forall("u", Formula::forall("v", !(first | second) | graph));

    assert_projection(&Formula::exists("z", both), "a", |a| a.pow(4) == 1);
}

#[test]
#[ignore = "release timing probe; run with --ignored --nocapture --test-threads=1"]
fn calc_vs_lazard_cad_even_power_balls() {
    let [x, y, z, a] = ["x", "y", "z", "a"].map(Expr::symbol);
    for degree in [4, 6, 8] {
        // Every bound variable has degree > 2 and neither conjunction has an equality pivot.
        let section = x.pow_i64(degree).unwrap() + y.pow_i64(degree).unwrap() - 1;
        let ball = atom(&section + z.pow_i64(degree).unwrap(), Le);
        let corner = atom(&x - 1, Ge) & atom(&y - 1, Ge) & atom(&z - 1, Ge);
        let unsat = Formula::exists(
            "x",
            Formula::exists("y", Formula::exists("z", ball & corner)),
        );
        let cap = atom(section, Le) & atom(&x - &a, Ge) & atom(y.clone(), Gt);
        let projection = Formula::exists("x", Formula::exists("y", cap));

        let start = Instant::now();
        let calc = decide(&unsat, CalcLimits::unbounded()).unwrap();
        let calc_time = start.elapsed();
        let start = Instant::now();
        let cad = unsat.decide().unwrap();
        let cad_time = start.elapsed();
        eprintln!("3D UNSAT degree={degree}: CAlC={calc_time:?}, Lazard CAD={cad_time:?}");
        assert!(!calc && cad.is_false());

        let start = Instant::now();
        let calc = eliminate_quantifiers(&projection, CalcLimits::unbounded()).unwrap();
        let calc_time = start.elapsed();
        let start = Instant::now();
        let cad = projection.eliminate_quantifiers().unwrap();
        let cad_time = start.elapsed();
        eprintln!("2D cap QE degree={degree}: CAlC={calc_time:?}, Lazard CAD={cad_time:?}");
        assert_values("CAlC", &calc, "a", |a| a < 1);
        assert_values("Lazard CAD", &cad, "a", |a| a < 1);
    }
}

fn assert_feasible(formula: &Formula, expected: bool) {
    let free = formula.free_variables();
    let witness = solve(formula, CalcLimits::unbounded()).unwrap();
    assert_eq!(witness.is_some(), expected, "{formula}");
    if let Some(point) = witness {
        assert_eq!(point.len(), free.len());
        assert!(
            formula.evaluate(&point, CadLimits::unbounded()).unwrap(),
            "{point:?}"
        );
    }
    let closed = free
        .into_iter()
        .rfold(formula.clone(), |body, var| Formula::exists(var, body));
    let baseline = closed.eliminate_quantifiers().unwrap();
    assert_eq!(
        baseline.evaluate(&[], CadLimits::unbounded()).unwrap(),
        expected,
        "{closed}"
    );
}

fn assert_projection(formula: &Formula, parameter: &str, expected: impl Fn(i64) -> bool) {
    let limits = CalcLimits::unbounded();
    let calc = eliminate_quantifiers(formula, limits).unwrap();
    assert_values("CAlC", &calc, parameter, &expected);
    let hybrid = qe::eliminate_quantifiers_hybrid(formula, limits).unwrap();
    assert_values("hybrid", &hybrid, parameter, &expected);
    let baseline = formula.eliminate_quantifiers().unwrap();
    assert_values("baseline", &baseline, parameter, expected);
}

fn assert_values(engine: &str, result: &Formula, parameter: &str, expected: impl Fn(i64) -> bool) {
    let variable = Symbol::new(parameter);
    assert_eq!(
        result.free_variables(),
        [variable.clone()].into(),
        "{engine}: {result}"
    );
    for value in -5_i64..=5 {
        let exact = RealAlgebraic::from_rational(BigRational::from_integer(value.into())).unwrap();
        let point = [(variable.clone(), exact)];
        assert_eq!(
            result.evaluate(&point, CadLimits::unbounded()).unwrap(),
            expected(value),
            "{engine} at {parameter}={value}: {result}"
        );
    }
}

fn atom(expression: Expr, relation: RelationOp) -> Formula {
    Formula::atom(Polynomial::from_expr(&expression).unwrap(), relation)
}
