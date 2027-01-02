//! Stratified ODE benchmarks; IDs refer to Nasser M. Abbasi’s public tables,
//! not to a presumed numbering in every edition of the original books:
//! - K: Kamke, problem column, sections 1.1, 1.3 and 1.7 of
//!   <https://www.12000.org/my_notes/solving_ODE/current_version/chapters/Differential_Gleichungen_E_Kamke_3rd_ed_Chelsea_Pub_NY_1948/Ch1.htm>.
//! - M: Murphy, ODE column of <https://www.12000.org/my_notes/Murphy_ODE/reports/maple_2021_1_and_mma_12_3_1/KERNELsection3.htm>.
//!
//! Parameter choices are explicit. Only the equations are inputs: replay
//! differentiates returned objects without using a solver’s verification flag.

use super::{
    DarbouxSearch, LieAnsatz, LieFirstIntegral, PrelleSingerLimits, darboux_polynomials,
    prelle_singer, reduce_second_order_lie, second_order_point_symmetries, solve_first_order_lie,
};
use crate::math::RationalFunctionMatrix;
use crate::math::diffeq::higher_order_ode::solve_nth_order_constant_ode;
use crate::math::diffeq::kovacic::{KovacicOutcome, solve_kovacic};
use crate::math::diffeq::ode::{
    FirstOrderOde, OdeSolveOutcome, solve_clairaut, solve_first_integral, solve_first_order_ode,
    solve_riccati_with_particular,
};
use crate::math::diffeq::second_order_ode::{SecondOrderConditions, solve_second_order_equation};
use crate::math::differentiate;
use crate::math::simplify::{BridgeOptions, together_expr};
use crate::{Expr, RationalFunction, Symbol, parse_expr, simplify_elementary, substitute};

#[test]
fn murphy_linear_family_satisfies_the_inhomogeneous_equation() {
    let [x, y, c] = ["x", "y", "C"].map(Symbol::new);
    // M4: y′ = a + bx + cy with (a,b,c) = (2,-3,4).
    let ode = FirstOrderOde::new(x, y, expr("1"), expr("3*x-2-4*y"));
    let OdeSolveOutcome::Solved(solution) = solve_first_order_ode(&ode, &c).unwrap() else {
        panic!("M4: expected an explicit family")
    };
    check_linear(
        "M4",
        &[expr("-4"), expr("1")],
        &expr("2-3*x"),
        solution.expression(),
        &[c],
        0,
    );
}

#[test]
fn implicit_families_annihilate_the_original_differential_form() {
    let [x, y] = ["x", "y"].map(Symbol::new);
    // N y′ + M = 0, before dividing by N or changing dependent variable.
    for (id, n, m) in [
        ("K12", "1", "y^2-1"),
        ("K17", "1", "4-y^2-3*y"),
        ("M64", "1", "-x*y*(y+3)"),
        ("K101", "x", "x*y^2-y"),
        ("M84", "1", "y*(1-x*y^2)"),
        ("K150", "x^2+1", "2*x*y-2*x^2"),
        ("K223", "2*y-x", "-y-2*x"),
        ("M476", "x^3+2*y", "-3*x*(2-x*y)"),
        ("M85 (a=1,b=-2)", "1", "-y^2*(1-2*x*y)"),
        ("M438", "x-y", "-y"),
    ] {
        let [n, m] = [n, m].map(expr);
        let ode = FirstOrderOde::new(x.clone(), y.clone(), n.clone(), m.clone());
        let result = solve_first_integral(&ode)
            .unwrap()
            .unwrap_or_else(|| panic!("{id}: missing integral"));
        let f = result.expression();
        let fy = diff(f, &y);
        assert!(
            !together_expr(&fy, BridgeOptions::default())
                .unwrap()
                .is_zero(),
            "{id}: constant integral"
        );
        assert_zero(id, n * diff(f, &x) - m * fy);
    }
}

#[test]
fn kamke_riccati_integral_survives_the_inverse_shift() {
    let [x, y] = ["x", "y"].map(Symbol::new);
    let ode = FirstOrderOde::new(x.clone(), y.clone(), expr("x^2"), expr("x^2*y^2+4*x*y+2"));
    let result = solve_riccati_with_particular(&ode, &expr("-x^-1"))
        .unwrap()
        .unwrap();
    let f = result.expression();
    assert!(!rational(&diff(f, &y)).is_zero());
    assert_zero(
        "K140",
        expr("x^2") * diff(f, &x) - expr("x^2*y^2+4*x*y+2") * diff(f, &y),
    );
}

#[test]
fn murphy_clairaut_lines_and_envelopes_obey_the_contact_equation() {
    let [x, y, p] = ["x", "y", "p"].map(Symbol::new);
    for (id, source) in [("M785", "p^2+x*p-y"), ("M789", "p^2+(1-x)*p+y")] {
        let equation = expr(source);
        let result = solve_clairaut(&equation, &x, &y, &p).unwrap().unwrap();
        let line = result.general();
        let slope = diff(line, &x);
        assert_zero(id, &slope - expr("p"));
        assert_zero(id, at(&equation, [("y", line.clone()), ("p", slope)]));

        let (abscissa, ordinate) = result.envelope().unwrap();
        let dx = diff(abscissa, &p);
        assert!(!rational(&dx).is_zero(), "{id}: degenerate envelope");
        let slope = diff(ordinate, &p).div(&dx).unwrap();
        assert_zero(id, &slope - expr("p"));
        assert_zero(
            id,
            at(
                &equation,
                [
                    ("x", abscissa.clone()),
                    ("y", ordinate.clone()),
                    ("p", slope),
                ],
            ),
        );
    }
}

#[test]
fn darboux_cofactors_and_prelle_singer_primitives_replay_on_the_original_field() {
    let [x, y] = ["x", "y"].map(Symbol::new);
    for (id, numerator, denominator, line_count) in [
        ("K96", "y^2-1", "x", 3),
        ("K137", "y^2+x*y", "x^2", 2),
        ("M83", "x*y^3", "1", 1),
    ] {
        let [m, n] = [numerator, denominator].map(expr);
        let omega = m.div(&n).unwrap();
        let DarbouxSearch::Finite(lines) = darboux_polynomials(&omega, &x, &y, 1, None).unwrap()
        else {
            panic!("{id}: expected finitely many invariant lines")
        };
        assert_eq!(lines.len(), line_count, "{id}");
        for line in lines {
            let f = line.polynomial;
            assert!(
                f.contains_symbol(&x) || f.contains_symbol(&y),
                "{id}: constant curve"
            );
            assert_zero(
                id,
                &n * diff(&f, &x) + &m * diff(&f, &y) - line.cofactor * f,
            );
        }
        let limits = PrelleSingerLimits::unbounded().with_max_degree(1);
        let result = prelle_singer(&omega, &x, &y, limits).unwrap().unwrap();
        check_one_form(id, &omega, &result);
    }
}

#[test]
fn translation_invariant_riccati_equations_have_closed_first_integrals() {
    let [x, y] = ["x", "y"].map(Symbol::new);
    for (id, rhs) in [("K19", "(x+y)^2"), ("M44", "(x-y)^2")] {
        let omega = expr(rhs);
        let result =
            solve_first_order_lie(&omega, &x, &y, &LieAnsatz::Polynomial { degree: 0 }).unwrap();
        check_one_form(id, &omega, &result);
    }
}

#[test]
fn reduced_equations_reconstruct_the_original_acceleration() {
    let [x, y, p] = ["x", "y", "p"].map(Symbol::new);
    for (id, source) in [
        ("K1591", "y^2"),
        ("K1680", "-(1+p^2)*(x^2+1)^-1"),
        ("K1701", "(p^2-1)*y^-1"),
    ] {
        let rhs = expr(source);
        let basis =
            second_order_point_symmetries(&rhs, &x, &y, &p, &LieAnsatz::Polynomial { degree: 0 })
                .unwrap();
        let reduction = reduce_second_order_lie(&rhs, &x, &y, &p, &basis[0], None).unwrap();
        let [r, s] = reduction.coordinates().variables();
        let [original_x, original_y] = reduction.coordinates().inverse();
        let v = reduction.velocity();
        let g = reduction.right_hand_side();
        assert!(
            !g.contains_symbol(s),
            "{id}: reduced ODE still depends on s"
        );

        // Reconstruct via the inverse chart, not the solver’s forward prolongation.
        let dr = |f: &Expr| diff(f, r) + Expr::symbol(v.name()) * diff(f, s) + g * diff(f, v);
        let dx = dr(original_x);
        let slope = dr(original_y).div(&dx).unwrap();
        let force = at(
            &rhs,
            [
                ("x", original_x.clone()),
                ("y", original_y.clone()),
                ("p", slope.clone()),
            ],
        );
        assert_zero(id, dr(&slope) - dx * force);
    }
}

#[test]
fn second_order_families_span_both_initial_data() {
    let constants = ["A", "B"].map(Symbol::new);
    for (id, coefficients, forcing, point) in [
        ("K1002", ["1", "0", "1"], "0", 0),
        ("K1146", ["-6", "0", "x^2"], "0", 1),
        ("M1236", ["1", "-2", "1"], "(x-6)*x^2", 0),
        ("M1245", ["5", "2", "1"], "0", 0),
    ] {
        let operator = coefficients.map(expr);
        let forcing = expr(forcing);
        let solution = solve_second_order_equation(
            &operator,
            &forcing,
            Symbol::new("x"),
            SecondOrderConditions::General,
            constants.each_ref(),
        )
        .unwrap();
        check_linear(
            id,
            &operator,
            &forcing,
            solution.expression(),
            &constants,
            point,
        );
    }
}

#[test]
fn kovacic_algebraic_branches_obey_the_ungauged_riccati_equation() {
    let x = Symbol::new("x");
    let w = Expr::symbol("w");
    for (id, a, b, degree) in [
        ("K1011", "0", "-x^2-1", 1),
        ("K1135", "1/2*x^-1", "-1/4*x^-1", 2),
        ("M1285", "-x", "2", 1),
    ] {
        let [a, b] = [a, b].map(expr);
        let KovacicOutcome::Liouvillian(solution) = solve_kovacic(&a, &b, &x).unwrap() else {
            panic!("{id}: missing algebraic branch")
        };
        let coefficients = solution.riccati_polynomial();
        assert_eq!(coefficients.len(), degree + 1, "{id}");
        assert_zero(id, &coefficients[degree] - 1);
        let polynomial = coefficients
            .iter()
            .rev()
            .fold(expr("0"), |acc, c| acc * &w + c);
        let gauge = solution.gauge_logarithmic_derivative();
        let u = &w + &gauge;
        // u = y′/y = w + gauge. Every branch of P(x,w) = 0 must be tangent
        // to w′ = -u² - au - b - gauge′. Leading terms determine the quotient.
        let velocity = -(&u * &u) - &a * u - b - diff(&gauge, &x);
        let transport = diff(&polynomial, &x) + velocity * diff(&polynomial, &Symbol::new("w"));
        let quotient = &coefficients[degree - 1] - Expr::integer(degree) * (&w + 2 * gauge + a);
        assert_zero(id, transport - quotient * polynomial);
    }
}

#[test]
fn murphy_resonance_and_repeated_roots_give_full_solution_families() {
    let [x, y] = ["x", "y"].map(Symbol::new);
    for (id, coefficients, forcing) in [
        ("M2102", &[2, -3, 0, 1][..], "x^2*exp(x)"),
        ("M2219", &[1, 0, 2, 0, 1], "0"),
        ("M2224", &[1, 0, -2, 0, 1], "exp(x)+4"),
        ("M2243", &[1, -4, 6, -4, 1], "0"),
    ] {
        let operator: Vec<_> = coefficients.iter().copied().map(Expr::integer).collect();
        let forcing = expr(forcing);
        let solution = solve_nth_order_constant_ode(&operator, &forcing, &y, &x).unwrap();
        check_linear(
            id,
            &operator,
            &forcing,
            solution.expression(),
            solution.integration_constants(),
            0,
        );
    }
}

#[test]
fn irregular_companion_gauges_transport_every_solution_in_the_original_coordinate() {
    use crate::math::diffeq::linear_ode_system::{ReductionPoint, moser_reduce, super_reduce};
    use num_rational::BigRational;

    // The first-order systems are derived here from Y = (y,y′), not additional
    // catalog entries. K1146 is regular singular in spite of its double pole.
    let x = Symbol::new("x");
    let zero = BigRational::from_integer(0.into());
    let origin = ReductionPoint::Finite(zero.clone());
    let infinity = ReductionPoint::Infinity;
    for (id, second_row, point, initial, rank) in [
        ("K1146 at zero", ["6*x^-2", "0"], &origin, 1, 0),
        ("K1146 at infinity", ["6*x^-2", "0"], &infinity, 1, 0),
        ("K1011", ["x^2+1", "0"], &infinity, 3, 2),
        ("K1135", ["1/4*x^-1", "-1/2*x^-1"], &infinity, 1, 1),
        ("M1285", ["-2", "x"], &infinity, 2, 2),
    ] {
        let entries = ["0", "1", second_row[0], second_row[1]].map(|s| rational(&expr(s)));
        let a = RationalFunctionMatrix::new(2, 2, entries.into()).unwrap();
        for reduce in [moser_reduce, super_reduce] {
            let result = reduce(&a, &x, point).unwrap();
            assert_eq!(result.initial_rank(), initial, "{id}");
            assert_eq!(result.poincare_rank(), rank, "{id}");
            let t = result.gauge();
            let b = result.reduced();
            assert!(!t.determinant().unwrap().is_zero(), "{id}: singular gauge");
            let delta = a.mul(t).unwrap().sub(&t.mul(b).unwrap()).unwrap();
            for (entry, difference) in t.entries().iter().zip(delta.entries()) {
                assert_zero(
                    id,
                    diff(&entry.to_expr().unwrap(), &x) - difference.to_expr().unwrap(),
                );
            }

            // Independently bound the pole of z^(p+1) B(x(z)) dx/dz at z = 0.
            let z = Expr::symbol("z");
            let chart = if point == &origin {
                z.clone()
            } else {
                expr("z^-1")
            };
            let scale = Expr::pow(z, rank + 1).unwrap() * diff(&chart, &Symbol::new("z"));
            let mut leading = false;
            for entry in b.entries() {
                let local = &scale * at(&entry.to_expr().unwrap(), [("x", chart.clone())]);
                let value = rational(&local)
                    .evaluate(&[(Symbol::new("z"), zero.clone())].into())
                    .unwrap();
                leading |= value != zero;
            }
            assert!(rank == 0 || leading, "{id}: overestimated pole order");
        }
    }
}

fn check_one_form(id: &str, omega: &Expr, result: &LieFirstIntegral) {
    let [x, y] = ["x", "y"].map(Symbol::new);
    let [a, b] = result.quadrature().coefficients();
    assert!(!rational(b).is_zero(), "{id}: vacuous first integral");
    assert_zero(id, diff(a, &y) - diff(b, &x));
    assert_zero(id, a + omega * b);
    let primitive = result.primitive().unwrap();
    assert_zero(id, diff(primitive, &x) - a);
    assert_zero(id, diff(primitive, &y) - b);
}

fn check_linear(
    id: &str,
    operator: &[Expr],
    forcing: &Expr,
    solution: &Expr,
    constants: &[Symbol],
    point: i64,
) {
    assert_eq!(constants.len() + 1, operator.len(), "{id}");
    let x = Symbol::new("x");
    let mut jet = solution.clone();
    let mut residual = -forcing;
    let mut wronskian = Vec::new();
    for (order, coefficient) in operator.iter().enumerate() {
        symrs_core::check_cancelled().unwrap();
        residual += coefficient * &jet;
        if order < constants.len() {
            let initial = at(&jet, [("x", Expr::integer(point))]);
            wronskian.push(
                constants
                    .iter()
                    .map(|c| rational(&simplify_elementary(&diff(&initial, c)).unwrap()))
                    .collect(),
            );
            jet = diff(&jet, &x);
        }
    }
    assert_zero(id, residual);
    // A single particular solution, or duplicate modes, also has zero residual.
    let matrix = RationalFunctionMatrix::from_rows(wronskian).unwrap();
    assert!(
        !matrix.determinant().unwrap().is_zero(),
        "{id}: singular initial jet"
    );
}

fn expr(source: &str) -> Expr {
    parse_expr(source).unwrap()
}

fn rational(value: &Expr) -> RationalFunction {
    RationalFunction::from_expr_algebraic(value).unwrap()
}

fn diff(value: &Expr, variable: &Symbol) -> Expr {
    differentiate(value, variable).unwrap()
}

fn at<const N: usize>(value: &Expr, substitutions: [(&str, Expr); N]) -> Expr {
    substitute(
        value,
        &substitutions
            .map(|(name, expr)| (Expr::symbol(name), expr))
            .into(),
    )
    .unwrap()
}

fn assert_zero(id: &str, residual: Expr) {
    let reduced = together_expr(&residual, BridgeOptions::default()).unwrap();
    assert!(reduced.is_zero(), "{id}: nonzero residual {reduced}");
}
