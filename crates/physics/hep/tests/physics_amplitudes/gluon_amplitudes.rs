use std::collections::HashMap;

use symrs_core::substitute;
use symrs_hep::amplitude::{AmplitudeOptions, tree_squared_amplitude};
use symrs_hep::{Expr, Model, Process};

#[allow(
    clippy::mutable_key_type,
    reason = "Expr only uses interior mutability for a stable hash cache"
)]
fn at_scattering_point(amplitude: &Expr, s: i32, t: i32, u: i32, nc: i32) -> Expr {
    let replacements: HashMap<_, _> = ["s", "t", "u", "Nc", "g_s", "m_q"]
        .into_iter()
        .zip([s, t, u, nc, 1, 0])
        .map(|(name, value)| (Expr::symbol(name), Expr::integer(value)))
        .collect();
    substitute(amplitude, &replacements).unwrap()
}

#[test]
fn four_gluon_tree_has_exact_non_abelian_interference() {
    let process = Process::new(Model::qcd(), ["g", "g"], ["g", "g"]);
    let summed = tree_squared_amplitude(&process, &AmplitudeOptions::four_dimensional()).unwrap();
    for (s, t, u, nc) in [(12, -5, -7, 3), (11, -2, -9, 2)] {
        let actual = at_scattering_point(&summed, s, t, u, nc);
        // Remove the initial-state average 1/[4 (Nc²-1)²] from the textbook result.
        let expected = Expr::mul([
            Expr::integer(16 * nc * nc * (nc * nc - 1)),
            Expr::add([
                Expr::integer(3),
                Expr::rational(-u * t, s * s).unwrap(),
                Expr::rational(-u * s, t * t).unwrap(),
                Expr::rational(-s * t, u * u).unwrap(),
            ]),
        ]);
        assert_eq!(
            actual.as_rational(),
            expected.as_rational(),
            "{actual} vs {expected}"
        );
    }
}

#[test]
fn quark_annihilation_to_two_gluons_has_both_color_structures() {
    let process = Process::new(Model::qcd(), ["q", "q~"], ["g", "g"]);
    let summed = tree_squared_amplitude(&process, &AmplitudeOptions::four_dimensional()).unwrap();
    for (s, t, u, nc) in [(12, -5, -7, 3), (11, -2, -9, 2)] {
        let actual = at_scattering_point(&summed, s, t, u, nc);
        let adjoint = nc * nc - 1;
        let expected = Expr::mul([
            Expr::integer(4 * nc * nc),
            Expr::add([
                Expr::mul([
                    Expr::rational(adjoint * adjoint, 2 * nc * nc * nc).unwrap(),
                    Expr::add([Expr::rational(u, t).unwrap(), Expr::rational(t, u).unwrap()]),
                ]),
                Expr::rational(-adjoint * (u * u + t * t), nc * s * s).unwrap(),
            ]),
        ]);
        assert_eq!(
            actual.as_rational(),
            expected.as_rational(),
            "{actual} vs {expected}"
        );
    }
}
