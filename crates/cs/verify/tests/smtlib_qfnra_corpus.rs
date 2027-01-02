//! Curated QF_NRA problems using the same normalized Formula for SymRS and SMT-LIB.
//! Set `SYMRS_DUMP_QFNRA=1` and run this target with `--nocapture` to emit the
//! inputs and separate exact point constraints for cross-checking in another solver.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use symrs::math::real_geometry::{CadLimits, formula::RealFormula};
use symrs::{Expr, Polynomial, RealAlgebraic, Symbol, real_roots};
use symrs_algebra::EliminationLimits;
use symrs_verify::smt::{
    Formula, RelationOp::*, SmtBackend, SmtLimits, SmtResult, SmtSolver, solve,
};

struct Witness<'a> {
    reals: &'a [(Symbol, RealAlgebraic)],
    props: &'a [(&'a str, bool)],
}

fn check(name: &str, formula: Formula, witness: Option<Witness<'_>>, limits: SmtLimits) {
    if std::env::var_os("SYMRS_DUMP_QFNRA").is_some() {
        print!("{}", smtlib(name, &formula, witness.as_ref()));
    }
    if let Some(point) = &witness {
        assert!(point.satisfies(&formula), "{name}: invalid reference point");
    }
    let calc = SmtSolver::new(limits).with_backend(SmtBackend::Calc);
    for decision in [solve(&formula, limits), calc.solve(&formula).unwrap()] {
        match (&witness, decision) {
            (None, SmtResult::Unsat) => {}
            (Some(point), SmtResult::Sat(model)) => {
                assert!(
                    model.satisfies(&formula, limits).unwrap(),
                    "{name}: invalid model"
                );
                for (variable, _) in point.reals {
                    model
                        .real(variable)
                        .unwrap_or_else(|| panic!("{name}: missing coordinate {}", variable.name()))
                        .verify_certificate()
                        .unwrap();
                }
            }
            (expected, actual) => panic!(
                "{name}: expected {}, got {actual:?}",
                if expected.is_some() { "SAT" } else { "UNSAT" }
            ),
        }
    }
}

impl Witness<'_> {
    fn satisfies(&self, formula: &Formula) -> bool {
        match formula {
            Formula::True => true,
            Formula::False => false,
            Formula::Prop(name) => self.props.iter().find(|(key, _)| *key == name).unwrap().1,
            Formula::Atom(p, op) => RealFormula::atom(p.clone(), *op)
                .evaluate(self.reals, CadLimits::default())
                .unwrap(),
            Formula::And(children) => children.iter().all(|child| self.satisfies(child)),
            Formula::Or(children) => children.iter().any(|child| self.satisfies(child)),
            Formula::Not(child) => !self.satisfies(child),
            Formula::Implies(a, b) => !self.satisfies(a) || self.satisfies(b),
            Formula::Iff(a, b) => self.satisfies(a) == self.satisfies(b),
        }
    }
}

fn smtlib(name: &str, formula: &Formula, point: Option<&Witness<'_>>) -> String {
    let mut declarations = BTreeMap::new();
    let assertion = smt_formula(formula, &mut declarations);
    let verdict = if point.is_some() { "sat" } else { "unsat" };
    let mut script = format!("; BEGIN QF_NRA {name} {verdict}\n(set-logic QF_NRA)\n");
    for (name, sort) in declarations {
        writeln!(script, "(declare-fun |{name}| () {sort})").unwrap();
    }
    writeln!(script, "(assert {assertion})\n(check-sat)").unwrap();
    if let Some(point) = point {
        writeln!(script, "; EXPECTED WITNESS").unwrap();
        for (variable, value) in point.reals {
            let equation = smt_polynomial(value.defining_polynomial(), Some(variable));
            let interval = value.isolating_interval();
            let lower = smt_rational(interval.lower());
            let upper = smt_rational(interval.upper());
            let name = variable.name();
            writeln!(
                script,
                "(assert (and (= {equation} 0) (< {lower} |{name}|) (< |{name}| {upper})))"
            )
            .unwrap();
        }
        for (name, truth) in point.props {
            writeln!(script, "(assert (= |{name}| {truth}))").unwrap();
        }
    }
    writeln!(script, "; END QF_NRA").unwrap();
    script
}

fn smt_formula(formula: &Formula, declarations: &mut BTreeMap<String, &str>) -> String {
    match formula {
        Formula::True => "true".into(),
        Formula::False => "false".into(),
        Formula::Prop(name) => {
            declarations.insert(name.clone(), "Bool");
            format!("|{name}|")
        }
        Formula::Atom(polynomial, relation) => {
            for variable in polynomial.variables() {
                declarations.insert(variable.name().into(), "Real");
            }
            let op = match relation {
                Eq => "=",
                Ne => "distinct",
                Lt => "<",
                Le => "<=",
                Gt => ">",
                Ge => ">=",
            };
            format!("({op} {} 0)", smt_polynomial(polynomial, None))
        }
        Formula::And(children) | Formula::Or(children) => {
            let op = if matches!(formula, Formula::And(_)) {
                "and"
            } else {
                "or"
            };
            let children = children
                .iter()
                .map(|child| smt_formula(child, declarations))
                .collect::<Vec<_>>()
                .join(" ");
            format!("({op} {children})")
        }
        Formula::Not(child) => format!("(not {})", smt_formula(child, declarations)),
        Formula::Implies(a, b) | Formula::Iff(a, b) => {
            let op = if matches!(formula, Formula::Implies(..)) {
                "=>"
            } else {
                "="
            };
            format!(
                "({op} {} {})",
                smt_formula(a, declarations),
                smt_formula(b, declarations)
            )
        }
    }
}

fn smt_polynomial(polynomial: &Polynomial, rename: Option<&Symbol>) -> String {
    let terms = polynomial
        .terms()
        .map(|(powers, coefficient)| {
            let mut factors = vec![smt_rational(coefficient)];
            for (variable, &power) in polynomial.variables().iter().zip(powers) {
                let variable = rename.unwrap_or(variable).name();
                factors.extend((0..power).map(|_| format!("|{variable}|")));
            }
            if factors.len() == 1 {
                factors.pop().unwrap()
            } else {
                format!("(* {})", factors.join(" "))
            }
        })
        .collect::<Vec<_>>();
    match terms.as_slice() {
        [] => "0".into(),
        [term] => term.clone(),
        _ => format!("(+ {})", terms.join(" ")),
    }
}

fn smt_rational(value: &BigRational) -> String {
    fn numeral(integer: &BigInt) -> String {
        if integer.sign() == Sign::Minus {
            format!("(- {})", integer.magnitude())
        } else {
            integer.to_string()
        }
    }
    let numerator = numeral(value.numer());
    if value.is_integer() {
        numerator
    } else {
        format!("(/ {numerator} {})", value.denom())
    }
}

fn rel(left: Expr, op: symrs_verify::smt::RelationOp, right: Expr) -> Formula {
    Formula::atom(
        Polynomial::from_expr(&add([left, mul([n(-1), right])])).unwrap(),
        op,
    )
}

fn and<const N: usize>(children: [Formula; N]) -> Formula {
    Formula::And(children.into())
}

fn or<const N: usize>(children: [Formula; N]) -> Formula {
    Formula::Or(children.into())
}

fn iff(a: Formula, b: Formula) -> Formula {
    Formula::Iff(Box::new(a), Box::new(b))
}

fn prop(name: &str) -> Formula {
    Formula::Prop(name.into())
}

fn n(value: i64) -> Expr {
    Expr::integer(value)
}
fn q(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}
fn add(terms: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::add(terms)
}
fn mul(terms: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::mul(terms)
}
fn pow(base: &Expr, degree: u32) -> Expr {
    Expr::pow(base.clone(), degree).unwrap()
}
fn sq(base: &Expr) -> Expr {
    pow(base, 2)
}

fn integer(value: i64) -> RealAlgebraic {
    rational(value, 1)
}

fn rational(numerator: i64, denominator: i64) -> RealAlgebraic {
    RealAlgebraic::from_rational(BigRational::new(numerator.into(), denominator.into())).unwrap()
}

fn root(degree: u32, numerator: i64, denominator: i64, index: usize) -> RealAlgebraic {
    let t = Expr::symbol("t");
    let polynomial =
        Polynomial::from_expr(&add([pow(&t, degree), q(-numerator, denominator)])).unwrap();
    real_roots(&polynomial)
        .unwrap()
        .into_iter()
        .nth(index)
        .unwrap()
}

macro_rules! case {
    (@limits) => { SmtLimits::default() };
    (@limits $limits:expr) => { $limits };
    ($name:ident($($variable:ident),+) $([$limits:expr])? $formula:block => sat [$($coordinate:ident = $value:expr),+ $(,)?] $(; [$($prop:ident = $truth:expr),+ $(,)?])?) => {
        #[test]
        fn $name() {
            $(let $variable = Expr::symbol(stringify!($variable));)+
            check(stringify!($name), $formula, Some(Witness {
                reals: &[$((Symbol::new(stringify!($coordinate)), $value)),+],
                props: &[$($((stringify!($prop), $truth)),+)?],
            }), case!(@limits $($limits)?));
        }
    };
    ($name:ident($($variable:ident),+) $([$limits:expr])? $formula:block => unsat) => {
        #[test]
        fn $name() {
            $(let $variable = Expr::symbol(stringify!($variable));)+
            check(stringify!($name), $formula, None, case!(@limits $($limits)?));
        }
    };
}

mod geometry {
    use super::*;

    case!(rational_circle_slice(x, y) {
        and([rel(add([sq(&x), sq(&y)]), Eq, n(1)), rel(x, Eq, q(3, 5)), rel(y, Gt, n(0))])
    } => sat [x = rational(3, 5), y = rational(4, 5)]);

    case!(ellipsoid_closed_tangent(x, y) {
        and([rel(add([sq(&x), mul([n(4), sq(&y)])]), Le, n(9)), rel(x, Ge, n(3))])
    } => sat [x = integer(3), y = integer(0)]);

    case!(ellipsoid_strict_tangent_gap(x, y) {
        and([rel(add([sq(&x), mul([n(4), sq(&y)])]), Le, n(9)), rel(x, Gt, n(3))])
    } => unsat);

    case!(annulus_outside_clearance(x, y) {
        let distance = add([sq(&x), sq(&y)]);
        and([rel(distance.clone(), Ge, n(4)), rel(distance, Lt, n(3))])
    } => unsat);

    case!(intersecting_equal_circles(x, y) {
        let shifted = add([x.clone(), n(-1)]);
        and([
            rel(add([sq(&x), sq(&y)]), Eq, n(1)),
            rel(add([sq(&shifted), sq(&y)]), Eq, n(1)),
            rel(y, Gt, n(0)),
        ])
    } => sat [x = rational(1, 2), y = root(2, 3, 4, 1)]);

    case!(parabolic_support_line(x, y) {
        and([rel(y.clone(), Ge, sq(&x)), rel(y, Le, add([mul([n(2), x]), n(-1)]))])
    } => sat [x = integer(1), y = integer(1)]);

    case!(parabolic_support_line_strict(x, y) {
        and([rel(y.clone(), Gt, sq(&x)), rel(y, Le, add([mul([n(2), x]), n(-1)]))])
    } => unsat);

    case!(cubic_cusp_tip_removed(x, y) {
        and([rel(sq(&y), Eq, pow(&x, 3)), rel(x, Le, n(0)), rel(y, Ne, n(0))])
    } => unsat);

    case!(hyperbola_inside_a_box(x, y) {
        and([
            rel(mul([x.clone(), y.clone()]), Eq, n(1)),
            rel(sq(&x), Lt, n(1)),
            rel(sq(&y), Le, n(1)),
        ])
    } => unsat);
}

mod physical_models {
    use super::*;

    case!(braking_at_distance_limit(v) {
        and([rel(sq(&v), Le, n(36)), rel(v, Ge, n(6))])
    } => sat [v = integer(6)]);

    case!(braking_past_distance_limit(v) {
        and([rel(sq(&v), Le, n(36)), rel(v, Gt, n(6))])
    } => unsat);

    case!(projectile_landing_time(t) {
        let height = add([n(1), mul([n(4), t.clone()]), mul([n(-5), sq(&t)])]);
        and([rel(height, Eq, n(0)), rel(t, Ge, n(0))])
    } => sat [t = integer(1)]);

    case!(routh_cubic_stable(a, b) {
        and([
            rel(mul([a.clone(), b.clone()]), Gt, n(2)),
            rel(a, Gt, n(0)),
            rel(b, Gt, n(0)),
        ])
    } => sat [a = rational(3, 2), b = integer(2)]);

    case!(routh_cubic_outside_stable_region(a, b) {
        and([
            rel(mul([a.clone(), b.clone()]), Gt, n(1)),
            rel(a.clone(), Gt, n(0)), rel(a, Le, n(1)),
            rel(b.clone(), Gt, n(0)), rel(b, Le, n(1)),
        ])
    } => unsat);

    case!(resistive_load_power_limit(i, v) {
        and([
            rel(v.clone(), Eq, mul([n(2), i.clone()])),
            rel(mul([v, i.clone()]), Le, n(8)),
            rel(i, Gt, n(2)),
        ])
    } => unsat);

    case!(bistable_mass_action_interior_equilibrium(u) {
        let rate = mul([u.clone(), add([n(1), mul([n(-1), u.clone()])]), add([u.clone(), q(-1, 4)])]);
        and([rel(rate, Eq, n(0)), rel(u.clone(), Gt, n(0)), rel(u, Lt, n(1))])
    } => sat [u = rational(1, 4)]);

    case!(isothermal_gas_feasible_pressure_and_volume(p, v) {
        and([
            rel(mul([p.clone(), v.clone()]), Eq, q(3, 2)),
            rel(p.clone(), Gt, n(1)), rel(p, Lt, n(2)),
            rel(v, Ge, n(1)),
        ])
    } => sat [p = rational(3, 2), v = integer(1)]);

    case!(covariance_matrix_at_rank_boundary(a, b, covariance) {
        and([
            rel(add([a.clone(), b.clone()]), Eq, n(2)),
            rel(a.clone(), Ge, n(0)), rel(b.clone(), Ge, n(0)),
            rel(mul([a, b]), Ge, sq(&covariance)),
            rel(covariance, Ge, n(1)),
        ])
    } => sat [a = integer(1), b = integer(1), covariance = integer(1)]);

    case!(covariance_exceeds_trace_bound(a, b, covariance) {
        and([
            rel(add([a.clone(), b.clone()]), Eq, n(2)),
            rel(a.clone(), Ge, n(0)), rel(b.clone(), Ge, n(0)),
            rel(mul([a, b]), Ge, sq(&covariance)),
            rel(covariance, Gt, n(1)),
        ])
    } => unsat);

    case!(strict_quadratic_lyapunov_descent(x) {
        let next = mul([q(3, 4), x.clone()]);
        and([rel(sq(&next), Ge, sq(&x)), rel(x, Ne, n(0))])
    } => unsat);
}

mod algebraic_fibers {
    use super::*;

    case!(positive_root_narrow_rational_sandwich(x) {
        and([rel(sq(&x), Eq, n(2)), rel(x.clone(), Gt, q(140, 99)), rel(x, Lt, q(99, 70))])
    } => sat [x = root(2, 2, 1, 1)]);

    case!(positive_root_above_upper_convergent(x) {
        and([rel(sq(&x), Eq, n(2)), rel(x, Ge, q(99, 70))])
    } => unsat);

    case!(negative_cubic_root_on_selected_branch(x) {
        and([rel(pow(&x, 3), Eq, n(-2)), rel(x.clone(), Gt, n(-2)), rel(x, Lt, n(-1))])
    } => sat [x = root(3, -2, 1, 0)]);

    case!(quartic_only_outer_positive_root(x) {
        let two = add([sq(&x), n(-2)]);
        let three = add([sq(&x), n(-3)]);
        and([rel(mul([two, three]), Eq, n(0)), rel(sq(&x), Gt, n(2)), rel(x, Gt, n(0))])
    } => sat [x = root(2, 3, 1, 1)]);

    case!(nested_radical_fiber(x, y) {
        and([rel(sq(&x), Eq, n(2)), rel(sq(&y), Eq, x), rel(y, Gt, n(0))])
    } => sat [x = root(2, 2, 1, 1), y = root(4, 2, 1, 1)]);

    case!(order_independent_quadratic_roots(x, y) {
        and([
            rel(sq(&x), Eq, n(2)), rel(sq(&y), Eq, n(3)),
            rel(x.clone(), Gt, n(0)), rel(y, Gt, x),
        ])
    } => sat [x = root(2, 2, 1, 1), y = root(2, 3, 1, 1)]);

    case!(positive_quartic_has_no_real_zero(x) {
        rel(add([pow(&x, 4), sq(&x), n(1)]), Eq, n(0))
    } => unsat);

    case!(rational_point_in_open_cubic_cell(x) {
        and([rel(pow(&x, 3), Lt, q(1, 4)), rel(x.clone(), Gt, q(1, 2)), rel(x, Lt, q(2, 3))])
    } => sat [x = rational(3, 5)]);

    case!(all_repeated_roots_excluded(x) {
        let shift_left = add([x.clone(), n(2)]);
        let shift_right = add([x.clone(), n(-1)]);
        and([
            rel(mul([sq(&shift_left), pow(&shift_right, 4)]), Eq, n(0)),
            rel(x.clone(), Ne, n(-2)), rel(x, Ne, n(1)),
        ])
    } => unsat);
}

mod boolean_guards {
    use super::*;

    case!(actuator_saturation_mode(x) {
        let enabled = prop("enabled");
        and([
            iff(enabled.clone(), rel(sq(&x), Ge, n(4))),
            enabled.clone().implies(rel(x, Le, n(-2))),
            enabled,
        ])
    } => sat [x = integer(-2)]; [enabled = true]);

    case!(learn_conflict_and_take_other_branch(x, y) {
        or([rel(sq(&x), Lt, n(0)), and([rel(sq(&y), Eq, n(2)), rel(y, Gt, n(0))])])
    } => sat [x = integer(0), y = root(2, 2, 1, 1)]);

    case!(both_algebraic_alternatives_conflict(x) {
        or([
            and([rel(sq(&x), Eq, n(2)), rel(x.clone(), Gt, n(0)), rel(x.clone(), Lt, n(1))]),
            and([rel(sq(&x), Eq, n(3)), rel(x, Ge, n(2))]),
        ])
    } => unsat);

    case!(boolean_mode_contradicts_energy_cap(y) {
        let enabled = prop("enabled");
        and([iff(enabled.clone(), rel(sq(&y), Ge, n(1))), enabled, rel(sq(&y), Le, q(1, 2))])
    } => unsat);

    case!(negated_strict_atom_keeps_irrational_boundary(x) {
        and([rel(sq(&x), Ge, n(2)), !rel(sq(&x), Gt, n(2)), rel(x, Gt, n(0))])
    } => sat [x = root(2, 2, 1, 1)]);

    case!(trip_is_strict_at_threshold(x) {
        let tripped = prop("tripped");
        and([iff(tripped.clone(), rel(pow(&x, 3), Gt, n(1))), !tripped, rel(x, Eq, n(1))])
    } => sat [x = integer(1)]; [tripped = false]);

    case!(negated_equivalence_on_nonnegative_branch(x) {
        and([
            rel(x.clone(), Ge, n(0)),
            !iff(rel(sq(&x), Lt, n(1)), rel(x, Lt, n(1))),
        ])
    } => unsat);

    case!(not_disequal_and_not_below_cubic_root(x) {
        and([!rel(pow(&x, 3), Ne, n(8)), !rel(x, Lt, n(2))])
    } => sat [x = integer(2)]);
}

mod positivity_and_degeneracy {
    use super::*;

    // Exact lifting of the sextic fibers can exceed the default matrix dimension cap.
    fn sextic_limits() -> SmtLimits {
        let elimination = EliminationLimits {
            max_sylvester_dimension: 48,
            ..EliminationLimits::default()
        };
        SmtLimits::new(
            2048,
            256,
            CadLimits::default().with_elimination_limits(elimination),
        )
    }

    fn motzkin(x: &Expr, y: &Expr) -> Expr {
        add([
            n(1),
            mul([pow(x, 4), sq(y)]),
            mul([sq(x), pow(y, 4)]),
            mul([n(-3), sq(x), sq(y)]),
        ])
    }

    case!(motzkin_has_no_negative_point(x, y) [sextic_limits()] {
        rel(motzkin(&x, &y), Lt, n(0))
    } => unsat);

    case!(motzkin_has_a_zero_on_the_positive_section(x, y) [sextic_limits()] {
        and([rel(motzkin(&x, &y), Le, n(0)), rel(x, Eq, n(1)), rel(y, Gt, n(0))])
    } => sat [x = integer(1), y = integer(1)]);

    // The affine chart z = 1 of the homogeneous Robinson sextic.
    case!(robinson_has_no_negative_point_in_affine_chart(x, y) [sextic_limits()] {
        let robinson = add([
            pow(&x, 6), pow(&y, 6), n(1),
            mul([n(3), sq(&x), sq(&y)]),
            mul([n(-1), pow(&x, 4), sq(&y)]), mul([n(-1), sq(&x), pow(&y, 4)]),
            mul([n(-1), pow(&x, 4)]), mul([n(-1), pow(&y, 4)]),
            mul([n(-1), sq(&x)]), mul([n(-1), sq(&y)]),
        ]);
        rel(robinson, Lt, n(0))
    } => unsat);

    case!(nullified_polynomial_allows_algebraic_fiber(x, y) {
        let vanished = mul([x.clone(), add([sq(&y), n(1)])]);
        and([
            rel(x.clone(), Ge, n(0)), rel(x, Le, n(0)),
            rel(vanished, Ge, n(0)),
            rel(sq(&y), Eq, n(2)), rel(y, Gt, n(0)),
        ])
    } => sat [x = integer(0), y = root(2, 2, 1, 1)]);

    case!(nullified_polynomial_cannot_be_strictly_positive(x, y) {
        let vanished = add([mul([sq(&x), sq(&y)]), mul([x.clone(), y])]);
        and([rel(x.clone(), Ge, n(0)), rel(x, Le, n(0)), rel(vanished, Gt, n(0))])
    } => unsat);

    case!(quadratic_loses_leading_coefficient_on_section(x, y) {
        let quadratic = add([mul([x.clone(), sq(&y)]), y.clone()]);
        and([rel(x, Eq, n(0)), rel(quadratic, Eq, n(3)), rel(y, Gt, n(0))])
    } => sat [x = integer(0), y = integer(3)]);

    case!(repeated_specialized_root_is_excluded(x, y) {
        let discriminant_branch = add([sq(&y), mul([n(-1), x.clone()])]);
        and([
            rel(x.clone(), Ge, n(0)), rel(x, Le, n(0)),
            rel(sq(&discriminant_branch), Le, n(0)), rel(y, Ne, n(0)),
        ])
    } => unsat);

    case!(shared_factor_excluded_from_both_equations(x, y) {
        let common = add([x, y.clone()]);
        and([
            rel(mul([common.clone(), add([y.clone(), n(-1)])]), Eq, n(0)),
            rel(mul([common.clone(), add([y, n(1)])]), Eq, n(0)),
            rel(common, Ne, n(0)),
        ])
    } => unsat);

    case!(normal_crossing_with_origin_removed(x, y) {
        and([
            rel(mul([x.clone(), y.clone()]), Eq, n(0)),
            rel(add([sq(&x), sq(&y)]), Gt, n(0)),
            rel(x, Gt, n(0)),
        ])
    } => sat [x = integer(1), y = integer(0)]);

    case!(no_negative_quartic_sum_of_squares(x, y) {
        let residual = add([y.clone(), mul([n(-1), sq(&x)])]);
        let difference = add([x, mul([n(-1), y])]);
        rel(add([sq(&residual), sq(&difference)]), Lt, n(0))
    } => unsat);
}
