//! End-to-end tree-amplitude benchmarks assembled from generated diagrams.

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use symrs_algebra::RationalFunction;
use symrs_core::{Expr, ExprView, substitute};
use symrs_hep::amplitude::{
    AmplitudeOptions, averaged_tree_squared_amplitude, flux_factor, flux_factor_squared,
    tree_squared_amplitude,
};
use symrs_hep::{
    ColorRepresentation, InteractionVertex, Kinematics, Model, Particle, Process, Spin, Statistics,
};

fn rational_eq(left: &Expr, right: &Expr) -> bool {
    let left = RationalFunction::from_expr_algebraic(left).expect("left side is rational");
    let right = RationalFunction::from_expr_algebraic(right).expect("right side is rational");
    left.sub(&right).expect("rational subtraction").is_zero()
}

fn assert_rational_eq(left: &Expr, right: &Expr) {
    assert!(
        rational_eq(left, right),
        "expected algebraic equality:\n  left  = {left}\n  right = {right}"
    );
}

fn e() -> Expr {
    Expr::symbol("e")
}

fn massless_fermion(name: &str, anti: &str, pdg: i32) -> Vec<Particle> {
    let k = Expr::symbol("k");
    let field = |name: &str, anti: &str, pdg: i32| Particle {
        name: name.to_owned(),
        anti_name: anti.to_owned(),
        pdg,
        spin: Spin::Fermion,
        statistics: Statistics::Fermion,
        color: ColorRepresentation::Singlet,
        mass: Expr::integer(0),
        propagator_numerator: Expr::apply("slash", [k.clone()]),
        propagator_denominator: Expr::apply("dot", [k.clone(), k.clone()]),
    };
    vec![field(name, anti, pdg), field(anti, name, -pdg)]
}

fn massless_qed() -> Model {
    let photon = Particle {
        name: "a".to_owned(),
        anti_name: "a".to_owned(),
        pdg: 22,
        spin: Spin::Vector,
        statistics: Statistics::Boson,
        color: ColorRepresentation::Singlet,
        mass: Expr::integer(0),
        propagator_numerator: Expr::mul([Expr::integer(-1), Expr::apply("metric", [])]),
        propagator_denominator: Expr::apply("dot", [Expr::symbol("k"), Expr::symbol("k")]),
    };
    let mut particles = vec![photon];
    particles.extend(massless_fermion("e-", "e+", 11));
    particles.extend(massless_fermion("mu-", "mu+", 13));
    let vertex = |anti: &str, particle: &str| InteractionVertex {
        particles: vec![anti.to_owned(), particle.to_owned(), "a".to_owned()],
        coupling: e(),
        lorentz_factor: Expr::symbol("gamma"),
        color_factor: Expr::integer(1),
    };
    Model::new(
        "massless QED",
        particles,
        vec![vertex("e+", "e-"), vertex("mu+", "mu-")],
    )
    .expect("consistent massless QED model")
}

fn power(base: Expr, exponent: i64) -> Expr {
    Expr::pow(base, exponent).expect("integer power")
}

fn t_over_u_plus_u_over_t() -> Expr {
    Expr::add([
        Expr::mul([
            Expr::symbol("t"),
            Expr::pow(Expr::symbol("u"), -1).expect("inverse"),
        ]),
        Expr::mul([
            Expr::symbol("u"),
            Expr::pow(Expr::symbol("t"), -1).expect("inverse"),
        ]),
    ])
}

fn reduce_by_mass_shell(expr: &Expr, mass_squared: &Expr) -> Expr {
    // Four-point mass-shell relation s + t + u = sum of external masses squared.
    let relations = HashMap::from([(
        Expr::symbol("s"),
        Expr::add([
            Expr::mul([Expr::integer(2), mass_squared.clone()]),
            Expr::mul([Expr::integer(-1), Expr::symbol("t")]),
            Expr::mul([Expr::integer(-1), Expr::symbol("u")]),
        ]),
    )]);
    substitute(expr, &relations).expect("substitution")
}

#[test]
fn massless_electron_positron_to_two_photons() {
    let process = Process::new(massless_qed(), ["e-", "e+"], ["a", "a"]);
    let amplitude =
        averaged_tree_squared_amplitude(&process, &AmplitudeOptions::four_dimensional())
            .expect("tree amplitude");
    let amplitude = reduce_by_mass_shell(&amplitude, &Expr::integer(0));
    let expected = Expr::mul([Expr::integer(2), power(e(), 4), t_over_u_plus_u_over_t()]);
    assert_rational_eq(&amplitude, &expected);
}

#[test]
fn massive_electron_positron_to_two_photons_matches_crossed_klein_nishina() {
    let process = Process::new(Model::qed(), ["e-", "e+"], ["a", "a"]);
    let amplitude =
        averaged_tree_squared_amplitude(&process, &AmplitudeOptions::four_dimensional())
            .expect("tree amplitude");
    let m2 = power(Expr::symbol("m_e"), 2);
    let big_t = Expr::add([
        Expr::symbol("t"),
        Expr::mul([Expr::integer(-1), m2.clone()]),
    ]);
    let big_u = Expr::add([
        Expr::symbol("u"),
        Expr::mul([Expr::integer(-1), m2.clone()]),
    ]);
    let r = Expr::add([
        Expr::pow(big_t.clone(), -1).expect("inverse"),
        Expr::pow(big_u.clone(), -1).expect("inverse"),
    ]);
    let expected = Expr::mul([
        Expr::integer(2),
        power(e(), 4),
        Expr::add([
            Expr::mul([
                big_t.clone(),
                Expr::pow(big_u.clone(), -1).expect("inverse"),
            ]),
            Expr::mul([
                big_u.clone(),
                Expr::pow(big_t.clone(), -1).expect("inverse"),
            ]),
            Expr::mul([Expr::integer(-4), m2.clone(), r.clone()]),
            Expr::mul([Expr::integer(-4), power(m2.clone(), 2), power(r, 2)]),
        ]),
    ]);
    let expected = reduce_by_mass_shell(&expected, &m2);
    let reduced = reduce_by_mass_shell(&amplitude, &m2);
    assert_rational_eq(&reduced, &expected);
}

#[test]
fn massless_muon_pair_production() {
    let process = Process::new(massless_qed(), ["e-", "e+"], ["mu-", "mu+"]);
    let amplitude =
        averaged_tree_squared_amplitude(&process, &AmplitudeOptions::four_dimensional())
            .expect("tree amplitude");
    let amplitude = reduce_by_mass_shell(&amplitude, &Expr::integer(0));
    let s = Expr::symbol("s");
    let expected = Expr::mul([
        Expr::integer(2),
        power(e(), 4),
        Expr::add([
            Expr::mul([
                power(Expr::symbol("t"), 2),
                Expr::pow(s.clone(), -2).expect("inverse"),
            ]),
            Expr::mul([
                power(Expr::symbol("u"), 2),
                Expr::pow(s, -2).expect("inverse"),
            ]),
        ]),
    ]);
    let expected = reduce_by_mass_shell(&expected, &Expr::integer(0));
    assert_rational_eq(&amplitude, &expected);
}

#[test]
fn massless_compton_scattering() {
    let process = Process::new(massless_qed(), ["e-", "a"], ["e-", "a"]);
    let amplitude =
        averaged_tree_squared_amplitude(&process, &AmplitudeOptions::four_dimensional())
            .expect("tree amplitude");
    let amplitude = reduce_by_mass_shell(&amplitude, &Expr::integer(0));
    let s = Expr::symbol("s");
    let u = Expr::symbol("u");
    let expected = Expr::mul([
        Expr::integer(-2),
        power(e(), 4),
        Expr::add([
            Expr::mul([u.clone(), Expr::pow(s.clone(), -1).expect("inverse")]),
            Expr::mul([s, Expr::pow(u, -1).expect("inverse")]),
        ]),
    ]);
    let expected = reduce_by_mass_shell(&expected, &Expr::integer(0));
    assert_rational_eq(&amplitude, &expected);
}

#[test]
fn flux_for_massless_and_massive_initial_states() {
    let process = Process::new(massless_qed(), ["e-", "e+"], ["a", "a"]);
    let s = Expr::symbol("s");
    let flux = flux_factor(&process, &s).expect("flux");
    let flux_squared = Expr::mul([flux.clone(), flux]);
    let kinematics = Kinematics::massless();
    let [p0, p1, ..] = kinematics.momenta();
    let direct = kinematics.flux(p0, p1).expect("initial pair flux");
    assert_rational_eq(&Expr::mul([direct.clone(), direct]), &flux_squared);
    assert_rational_eq(
        &flux_squared,
        &Expr::mul([Expr::integer(4), power(s.clone(), 2)]),
    );
    let squared = flux_factor_squared(&process, &s).expect("squared flux");
    assert_rational_eq(
        &squared,
        &Expr::mul([Expr::integer(4), power(s.clone(), 2)]),
    );

    let massive = Process::new(Model::qed(), ["e-", "e+"], ["a", "a"]);
    let squared = flux_factor_squared(&massive, &s).expect("massive squared flux");
    let expected = Expr::mul([
        Expr::integer(4),
        Expr::add([
            power(s.clone(), 2),
            Expr::mul([Expr::integer(-4), s, power(Expr::symbol("m_e"), 2)]),
        ]),
    ]);
    assert_rational_eq(&squared, &expected);
}

#[test]
fn scalar_phi_cubed_tree_amplitude() {
    let process = Process::new(Model::phi3(), ["phi", "phi"], ["phi", "phi"]);
    let amplitude = tree_squared_amplitude(&process, &AmplitudeOptions::four_dimensional())
        .expect("tree amplitude");
    assert!(!matches!(amplitude.view(), ExprView::Rational(_)));
}

fn massive_compton_expected(mass_squared: &Expr) -> Expr {
    let big_s = Expr::add([
        Expr::symbol("s"),
        Expr::mul([Expr::integer(-1), mass_squared.clone()]),
    ]);
    let big_u = Expr::add([
        Expr::symbol("u"),
        Expr::mul([Expr::integer(-1), mass_squared.clone()]),
    ]);
    let r = Expr::add([
        Expr::pow(big_s.clone(), -1).expect("inverse"),
        Expr::pow(big_u.clone(), -1).expect("inverse"),
    ]);
    Expr::mul([
        Expr::integer(2),
        power(e(), 4),
        Expr::add([
            Expr::mul([
                Expr::integer(-1),
                big_s.clone(),
                Expr::pow(big_u.clone(), -1).expect("inverse"),
            ]),
            Expr::mul([
                Expr::integer(-1),
                big_u.clone(),
                Expr::pow(big_s.clone(), -1).expect("inverse"),
            ]),
            Expr::mul([Expr::integer(4), mass_squared.clone(), r.clone()]),
            Expr::mul([
                Expr::integer(4),
                power(mass_squared.clone(), 2),
                power(r, 2),
            ]),
        ]),
    ])
}

#[test]
fn massive_compton_matches_crossed_klein_nishina() {
    let process = Process::new(Model::qed(), ["e-", "a"], ["e-", "a"]);
    let amplitude =
        averaged_tree_squared_amplitude(&process, &AmplitudeOptions::four_dimensional())
            .expect("tree amplitude");
    let m2 = power(Expr::symbol("m_e"), 2);
    let expected = reduce_by_mass_shell(&massive_compton_expected(&m2), &m2);
    let amplitude = reduce_by_mass_shell(&amplitude, &m2);
    assert_rational_eq(&amplitude, &expected);
}

#[test]
fn symbolic_dimensional_trace_specializes_to_four_dimensions() {
    let process = Process::new(massless_qed(), ["e-", "e+"], ["a", "a"]);
    let amplitude = averaged_tree_squared_amplitude(&process, &AmplitudeOptions::default())
        .expect("tree amplitude");
    let replacements = HashMap::from([(Expr::symbol("d"), Expr::integer(4))]);
    let specialized = substitute(&amplitude, &replacements).expect("d -> 4");
    let specialized = reduce_by_mass_shell(&specialized, &Expr::integer(0));
    let expected = Expr::mul([Expr::integer(2), power(e(), 4), t_over_u_plus_u_over_t()]);
    assert_rational_eq(&specialized, &expected);
}

fn massless_quark_model() -> Model {
    let k = Expr::symbol("k");
    let photon = Particle {
        name: "a".to_owned(),
        anti_name: "a".to_owned(),
        pdg: 22,
        spin: Spin::Vector,
        statistics: Statistics::Boson,
        color: ColorRepresentation::Singlet,
        mass: Expr::integer(0),
        propagator_numerator: Expr::mul([Expr::integer(-1), Expr::apply("metric", [])]),
        propagator_denominator: Expr::apply("dot", [k.clone(), k.clone()]),
    };
    let quark = Particle {
        name: "q".to_owned(),
        anti_name: "q~".to_owned(),
        pdg: 1,
        spin: Spin::Fermion,
        statistics: Statistics::Fermion,
        color: ColorRepresentation::Fundamental,
        mass: Expr::integer(0),
        propagator_numerator: Expr::apply("slash", [k.clone()]),
        propagator_denominator: Expr::apply("dot", [k.clone(), k.clone()]),
    };
    let antiquark = Particle {
        name: "q~".to_owned(),
        anti_name: "q".to_owned(),
        pdg: -1,
        color: ColorRepresentation::AntiFundamental,
        ..quark.clone()
    };
    let vertex = InteractionVertex {
        particles: vec!["q~".to_owned(), "q".to_owned(), "a".to_owned()],
        coupling: Expr::symbol("e_q"),
        lorentz_factor: Expr::symbol("gamma"),
        color_factor: Expr::symbol("color_delta"),
    };
    Model::new(
        "massless quark QED",
        vec![photon, quark, antiquark],
        vec![vertex],
    )
    .expect("consistent quark model")
}

#[test]
fn massless_quark_pair_to_two_photons_has_correct_color_average() {
    let process = Process::new(massless_quark_model(), ["q", "q~"], ["a", "a"]);
    let amplitude =
        averaged_tree_squared_amplitude(&process, &AmplitudeOptions::four_dimensional())
            .expect("tree amplitude");
    let amplitude = reduce_by_mass_shell(&amplitude, &Expr::integer(0));
    let expected = Expr::mul([
        Expr::integer(2),
        power(Expr::symbol("e_q"), 4),
        t_over_u_plus_u_over_t(),
        Expr::pow(Expr::symbol("Nc"), -1).expect("inverse"),
    ]);
    assert_rational_eq(&amplitude, &expected);
}

#[test]
fn scalar_phi_cubed_matches_sum_of_channels_squared() {
    let process = Process::new(Model::phi3(), ["phi", "phi"], ["phi", "phi"]);
    let amplitude = tree_squared_amplitude(&process, &AmplitudeOptions::four_dimensional())
        .expect("tree amplitude");
    let m2 = power(Expr::symbol("m_phi"), 2);
    let inverse = |invariant: &str| {
        Expr::pow(
            Expr::add([
                Expr::symbol(invariant),
                Expr::mul([Expr::integer(-1), m2.clone()]),
            ]),
            -1,
        )
        .expect("inverse")
    };
    let sum = Expr::add([inverse("s"), inverse("t"), inverse("u")]);
    let expected = Expr::mul([power(Expr::symbol("g_3"), 4), power(sum, 2)]);
    assert_rational_eq(&amplitude, &expected);
}
