//! End-to-end tests for parametric poles, UFO data, and final-state phase space.

#![allow(
    clippy::mutable_key_type,
    reason = "Expr and Symbol cache stable hashes"
)]

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{PI, TAU};

use symrs_algebra::RationalFunction;
use symrs_core::{Expr, substitute};
use symrs_hep::amplitude::{
    AmplitudeOptions, averaged_tree_squared_amplitude, tree_squared_amplitude,
};
use symrs_hep::phase_space::{
    BreitWignerChannel, CrossSectionOptions, FourMomentum, Histogram1D, Observable,
    PhaseSpaceError, PhaseSpaceGenerator, PhaseSpacePoint, Rambo, integrate_cross_section,
};
use symrs_hep::sector::{SectorDecomposition, SectorOptions};
use symrs_hep::{DiagramGenOptions, FeynmanGraph, Model, Process};

#[test]
fn one_loop_bubbles_match_analytic_laurent_coefficients() {
    let root5 = 5.0_f64.sqrt();
    let massive_finite = 2.0 - root5 * ((root5 + 1.0) / (root5 - 1.0)).ln();
    for (graph, powers, pole, finite) in [
        (
            FeynmanGraph::massless_bubble(Expr::integer(-1)),
            [1, 1],
            1.0,
            2.0,
        ),
        (
            FeynmanGraph::equal_mass_bubble(Expr::integer(1), Expr::integer(-1)),
            [1, 1],
            1.0,
            massive_finite,
        ),
        (
            FeynmanGraph::massless_bubble(Expr::integer(-1)),
            [3, 1],
            0.0,
            -1.0,
        ),
    ] {
        let polynomials = graph
            .symanzik(|_| unreachable!("bubble cut has a singleton"))
            .unwrap();
        let decomposition =
            SectorDecomposition::from_symanzik(&polynomials, &powers, 4, SectorOptions::default())
                .unwrap();
        assert_eq!(decomposition.sectors().len(), 2);
        let laurent = decomposition.laurent(0).unwrap();
        let values = laurent.evaluate(&BTreeMap::new(), 256).unwrap();
        assert_close(values.get(&-1).copied().unwrap_or(0.0), pole, 1e-10);
        assert_close(values[&0], finite, 2.1e-5);
    }
}

#[test]
fn massless_box_extracts_double_and_single_poles_and_finite_part() {
    let decomposition = SectorDecomposition::from_graph(
        &FeynmanGraph::massless_box(),
        |legs| match (legs[0].momentum_name(), legs[1].momentum_name()) {
            ("p1", "p2") => Expr::integer(-1),
            ("p1", "p3") => Expr::integer(-2),
            cut => panic!("unexpected planar box cut {cut:?}"),
        },
        &[1; 4],
        4,
        SectorOptions::default(),
    )
    .unwrap();
    assert!(decomposition.sectors().len() > 4);
    let laurent = decomposition.laurent(0).unwrap();
    let values = laurent.evaluate(&BTreeMap::new(), 56).unwrap();
    // At s=-1, t=-2 and with e^(γ_E ε), the coefficients are
    // 4/(st), -2 ln((-s)(-t))/(st), and (2 ln(-s) ln(-t) - 4π²/3)/(st).
    assert_close(values[&-2], 2.0, 1e-10);
    assert_close(values[&-1], -2.0_f64.ln(), 1e-5);
    assert_close(values[&0], -2.0 * PI.powi(2) / 3.0, 2e-3);
}

#[test]
fn ufo_qed_tree_matches_the_exact_muon_pair_amplitude() {
    let imported = Model::from_ufo_sources(
        "QED",
        [
            ("parameters.py", PARAMETERS),
            ("particles.py", QED_PARTICLES),
            ("couplings.py", QED_COUPLINGS),
            ("lorentz.py", LORENTZ),
            ("vertices.py", QED_VERTICES),
        ],
    )
    .unwrap();
    assert!(imported.report().unsupported().is_empty());
    assert_eq!(imported.parameters().len(), 5);
    assert_eq!(imported.model().particle("e+").unwrap().pdg, -11);
    let process = Process::new(imported.into_model(), ["e-", "e+"], ["mu-", "mu+"]);
    assert_eq!(
        process
            .generate_diagrams(0, &DiagramGenOptions::default())
            .len(),
        1
    );
    let actual =
        averaged_tree_squared_amplitude(&process, &AmplitudeOptions::four_dimensional()).unwrap();
    let [s, t, u] = ["s", "t", "u"].map(Expr::symbol);
    let expected = Expr::mul([
        Expr::integer(2),
        power(Expr::symbol("ee"), 4),
        power(s, -2),
        Expr::add([power(t, 2), power(u, 2)]),
    ]);
    assert_on_mass_shell(&actual, &expected);
}

#[test]
fn ufo_qcd_tree_preserves_nonabelian_interference() {
    let imported = Model::from_ufo_sources(
        "QCD",
        [
            ("parameters.py", PARAMETERS),
            ("particles.py", QCD_PARTICLES),
            ("couplings.py", QCD_COUPLINGS),
            ("lorentz.py", LORENTZ),
            ("vertices.py", QCD_VERTICES),
        ],
    )
    .unwrap();
    assert!(imported.report().unsupported().is_empty());
    assert_eq!(imported.model().particle("u~").unwrap().pdg, -2);
    let process = Process::new(imported.model().clone(), ["u", "u~"], ["g", "g"]);
    assert_eq!(
        process
            .generate_diagrams(0, &DiagramGenOptions::default())
            .len(),
        3
    );
    let actual = tree_squared_amplitude(&process, &AmplitudeOptions::four_dimensional()).unwrap();
    let [s, t, u, nc] = ["s", "t", "u", "Nc"].map(Expr::symbol);
    let adjoint = Expr::add([power(nc.clone(), 2), Expr::integer(-1)]);
    let abelian = Expr::mul([
        Expr::rational(1, 2).unwrap(),
        power(adjoint.clone(), 2),
        power(nc.clone(), -1),
        Expr::add([
            Expr::mul([u.clone(), power(t.clone(), -1)]),
            Expr::mul([t.clone(), power(u.clone(), -1)]),
        ]),
    ]);
    let nonabelian = Expr::mul([
        nc,
        adjoint,
        power(s, -2),
        Expr::add([power(t, 2), power(u, 2)]),
    ]);
    let expected = Expr::mul([
        Expr::integer(4),
        power(Expr::symbol("G"), 4),
        Expr::add([abelian, -nonabelian]),
    ]);
    assert_on_mass_shell(&actual, &expected);

    let gluons = Process::new(imported.into_model(), ["g"; 2], ["g"; 2]);
    assert_eq!(
        gluons
            .generate_diagrams(0, &DiagramGenOptions::default())
            .len(),
        4
    );
    let actual = tree_squared_amplitude(&gluons, &AmplitudeOptions::four_dimensional()).unwrap();
    for (s, t, u, nc) in [(12, -5, -7, 3), (11, -2, -9, 2)] {
        let point = ["s", "t", "u", "Nc", "G"]
            .into_iter()
            .zip([s, t, u, nc, 1])
            .map(|(symbol, value)| (Expr::symbol(symbol), Expr::integer(value)))
            .collect();
        let actual = substitute(&actual, &point).unwrap();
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
fn ufo_import_rejects_non_data_without_executing_it() {
    let invalid = "from object_library import all_particles, Particle
exec('raise SystemExit')
";
    let error = Model::from_ufo_sources("invalid", [("particles.py", invalid)]).unwrap_err();
    assert!(error.to_string().contains("particles.py"), "{error}");
}

#[test]
fn rambo_massless_volume_matches_closed_form_for_two_to_four_bodies() {
    let energy: f64 = 10.0;
    let s = energy.powi(2);
    let n2 = 1.0 / (8.0 * PI);
    let n3 = s / (256.0 * PI.powi(3));
    let n4 = s.powi(2) / (24.0 * (4.0 * PI).powi(5));
    for (n, expected) in [(2, n2), (3, n3), (4, n4)] {
        let map = Rambo::new(energy, vec![0.0; n]).unwrap();
        for i in 0..12 {
            let point = map.generate(&interior_point(map.dimensions(), i)).unwrap();
            assert_close(point.weight(), expected, 3e-15 * expected);
            assert_event(&point, energy, &vec![0.0; n]);
        }
    }
}

#[test]
fn rambo_massive_events_obey_four_momentum_and_the_mass_shell() {
    let energy: f64 = 9.0;
    for masses in [vec![2.0, 3.0], vec![1.0, 2.0, 2.5]] {
        let map = Rambo::new(energy, masses.clone()).unwrap();
        for i in 0..24 {
            let point = map.generate(&interior_point(map.dimensions(), i)).unwrap();
            assert_event(&point, energy, &masses);
            assert!(point.weight() > 0.0);
            if masses.len() == 2 {
                let s = energy.powi(2);
                let expected = ((s - 25.0) * (s - 1.0)).sqrt() / (s * 8.0 * PI);
                assert_close(point.weight(), expected, 1e-15);
            }
        }
    }
    assert_eq!(
        Rambo::new(4.0, [2.0, 3.0]).unwrap_err(),
        PhaseSpaceError::BelowThreshold
    );
    let threshold = Rambo::new(5.0, [2.0, 3.0])
        .unwrap()
        .generate(&[0.2, 0.4])
        .unwrap();
    assert_close(threshold.weight(), 0.0, 0.0);
    assert_event(&threshold, 5.0, &[2.0, 3.0]);
}

#[test]
fn massive_rambo_weight_integrates_the_three_body_volume() {
    let (energy, mass) = (5.0_f64, 2.0_f64);
    let rambo = Rambo::new(energy, [mass, 0.0, 0.0]).unwrap();
    let options = CrossSectionOptions {
        samples: 40_000,
        seed: 1953,
        incoming_masses: [0.0; 2],
        symmetry_factor: 1,
    };
    let result = integrate_cross_section(&rambo, options, |_| 1.0, &[]).unwrap();
    // ∫dM² √λ(s,M²,m²)/(128π³s) with 0 < M < W-m.
    let s = energy.powi(2);
    let integral = (s.powi(2) - mass.powi(4)) / 2.0 - 2.0 * s * mass.powi(2) * (energy / mass).ln();
    let expected = integral / (256.0 * PI.powi(3) * s.powi(2));
    assert_close(result.value(), expected, 4.0 * result.standard_error());
    assert_close(result.value(), expected, 0.01 * expected);
}

#[test]
fn resonant_mapping_includes_invariant_mass_jacobian_and_decay_boost() {
    let energy = 5.0_f64;
    for (pole, width) in [(2.0_f64, 0.2), (9.0_f64, 0.04)] {
        let map = BreitWignerChannel::new(energy, [0.0; 3], 2, pole, width).unwrap();
        let scale = pole * width;
        let shift = pole.powi(2);
        let range = ((energy.powi(2) - shift) / scale).atan() - (-shift / scale).atan();
        for i in 0..12 {
            let point = map.generate(&interior_point(map.dimensions(), i)).unwrap();
            assert_event(&point, energy, &[0.0; 3]);
            let momenta = point.momenta();
            let m2 = (momenta[0] + momenta[1]).mass_squared();
            assert!((0.0..energy.powi(2)).contains(&m2));
            let jac = range * scale * (1.0 + ((m2 - shift) / scale).powi(2));
            let expected = jac * (1.0 - m2 / energy.powi(2)) / (TAU * (8.0 * PI).powi(2));
            assert_close(point.weight(), expected, 1e-12);
        }
    }
}

#[test]
fn monte_carlo_reproduces_qed_total_and_differential_cross_sections() {
    let (energy, alpha) = (10.0_f64, 1.0 / 137.0);
    let map = Rambo::new(energy, [0.0; 2]).unwrap();
    let options = CrossSectionOptions {
        samples: 64_000,
        seed: 42,
        incoming_masses: [0.0; 2],
        symmetry_factor: 1,
    };
    let cosine = |point: &PhaseSpacePoint| 2.0 * point.momenta()[0].spatial()[2] / energy;
    let observables = [Observable {
        bin_edges: &[-1.0, -0.5, 0.0, 0.5, 1.0],
        measure: &cosine,
    }];
    let run = || {
        integrate_cross_section(
            &map,
            options,
            |point| (4.0 * PI * alpha).powi(2) * (1.0 + cosine(point).powi(2)),
            &observables,
        )
        .unwrap()
    };
    let pool = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    };
    let result = pool(3).install(run);
    assert_eq!(result, pool(1).install(run));
    let expected = 4.0 * PI * alpha.powi(2) / (3.0 * energy.powi(2));
    assert_close(result.value(), expected, 0.01 * expected);
    assert_close(result.value(), expected, 3.0 * result.standard_error());
    let mut total_binned = 0.0;
    for bin in result.histograms()[0].bins() {
        let primitive = |c: f64| c + c.powi(3) / 3.0;
        let expected_bin = expected * 3.0 / 8.0 * (primitive(bin.upper) - primitive(bin.lower));
        assert_close(bin.weight, expected_bin, 3.0 * bin.error);
        total_binned += bin.weight;
    }
    assert_close(total_binned, result.value(), 1e-15 * expected);
}

#[test]
fn massive_incoming_flux_and_symmetry_factor_normalize_constant_matrix_element() {
    let map = Rambo::new(6.0, [0.0; 2]).unwrap();
    let options = CrossSectionOptions {
        samples: 2,
        seed: 0,
        incoming_masses: [1.0, 2.0],
        symmetry_factor: 2,
    };
    let result = integrate_cross_section(&map, options, |_| 1.0, &[]).unwrap();
    let expected = 1.0 / (8.0 * PI * 4.0 * (27.0_f64 * 35.0).sqrt());
    assert_close(result.value(), expected, 1e-17);
    assert_close(result.standard_error(), 0.0, 0.0);
    let mut hist = Histogram1D::new([0.0, 0.5, 1.0]).unwrap();
    assert!(hist.fill(0.5, -2.0).unwrap());
    assert!(hist.fill(1.0, 4.0).unwrap());
    assert!(!hist.fill(-1.0, 100.0).unwrap());
    let (density, density_error) = hist.bins().nth(1).unwrap().density();
    assert_close(density, 4.0, 0.0);
    assert_close(density_error, 2.0 * 20.0_f64.sqrt(), 0.0);
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual:.16e} != {expected:.16e} (absolute tolerance {tolerance:.3e})"
    );
}

fn assert_event(point: &PhaseSpacePoint, energy: f64, masses: &[f64]) {
    let momenta = point.momenta();
    assert_eq!(momenta.len(), masses.len());
    for (p, m) in momenta.iter().zip(masses) {
        assert_close(p.mass_squared(), m.powi(2), 1e-12);
    }
    let total = momenta
        .iter()
        .copied()
        .fold(FourMomentum::default(), |a, b| a + b);
    assert_close(total.energy(), energy, 1e-12);
    for x in total.spatial() {
        assert_close(x, 0.0, 1e-12);
    }
}

fn interior_point(dimensions: usize, i: usize) -> Vec<f64> {
    (0..dimensions)
        .map(|d| (((i + 1) * (d + 2) * 131 + d * 17) % 997) as f64 / 997.0 + 0.5 / 997.0)
        .collect()
}

fn power(expr: Expr, exponent: i64) -> Expr {
    Expr::pow(expr, exponent).unwrap()
}

fn assert_on_mass_shell(actual: &Expr, expected: &Expr) {
    let relations = HashMap::from([(
        Expr::symbol("s"),
        -Expr::add([Expr::symbol("t"), Expr::symbol("u")]),
    )]);
    let rational = |expression| {
        RationalFunction::from_expr_algebraic(&substitute(expression, &relations).unwrap()).unwrap()
    };
    assert!(
        rational(actual).sub(&rational(expected)).unwrap().is_zero(),
        "
actual: {actual}
expected: {expected}"
    );
}

const PARAMETERS: &str = r#"
from object_library import all_parameters, Parameter
import cmath

ZERO = Parameter(name = 'ZERO',
                 nature = 'internal',
                 type = 'real',
                 value = '0.0',
                 texname = '0')
aEW = Parameter(name = 'aEW',
                nature = 'external',
                type = 'real',
                value = 0.0072973525693,
                texname = '\\alpha _{EW}',
                lhablock = 'SMINPUTS',
                lhacode = [1])
aS = Parameter(name = 'aS', nature = 'external', type = 'real', value = 0.118,
               texname = '\\alpha _s', lhablock = 'SMINPUTS', lhacode = [3])
ee = Parameter(name = 'ee', nature = 'internal', type = 'real',
               value = '2*cmath.sqrt(aEW)*cmath.sqrt(cmath.pi)', texname = 'e')
G = Parameter(name = 'G', nature = 'internal', type = 'real',
              value = '2*cmath.sqrt(aS)*cmath.sqrt(cmath.pi)', texname = 'G')
"#;

const QED_PARTICLES: &str = r#"
from object_library import all_particles, Particle
import parameters as Param

a = Particle(pdg_code = 22, name = 'a', antiname = 'a', spin = 3, color = 1,
             mass = Param.ZERO, width = Param.ZERO, texname = 'a', antitexname = 'a',
             charge = 0, line = 'wavy', LeptonNumber = 0, GhostNumber = 0)
e__minus__ = Particle(pdg_code = 11, name = 'e-', antiname = 'e+', spin = 2, color = 1,
                     mass = Param.ZERO, width = Param.ZERO, texname = 'e^-', antitexname = 'e^+',
                     charge = -1, line = 'straight', LeptonNumber = 1, GhostNumber = 0)
e__plus__ = e__minus__.anti()
mu__minus__ = Particle(pdg_code = 13, name = 'mu-', antiname = 'mu+', spin = 2, color = 1,
                      mass = Param.ZERO, width = Param.ZERO, texname = 'mu^-', antitexname = 'mu^+',
                      charge = -1, line = 'straight', LeptonNumber = 1, GhostNumber = 0)
mu__plus__ = mu__minus__.anti()
"#;

const QCD_PARTICLES: &str = r#"
from object_library import all_particles, Particle
import parameters as Param

g = Particle(pdg_code = 21, name = 'g', antiname = 'g', spin = 3, color = 8,
             mass = Param.ZERO, width = Param.ZERO, texname = 'g', antitexname = 'g',
             charge = 0, line = 'curly', LeptonNumber = 0, GhostNumber = 0)
u = Particle(pdg_code = 2, name = 'u', antiname = 'u~', spin = 2, color = 3,
             mass = Param.ZERO, width = Param.ZERO, texname = 'u', antitexname = 'u~',
             charge = 2/3, line = 'straight', LeptonNumber = 0, GhostNumber = 0)
u__tilde__ = u.anti()
"#;

const QED_COUPLINGS: &str = r#"
from object_library import all_couplings, Coupling
GC_3 = Coupling(name = 'GC_3', value = '-(ee*complex(0,1))', order = {'QED':1})
"#;

const QCD_COUPLINGS: &str = r#"
from object_library import all_couplings, Coupling
GC_10 = Coupling(name = 'GC_10', value = '-G', order = {'QCD':1})
GC_11 = Coupling(name = 'GC_11', value = 'complex(0,1)*G', order = {'QCD':1})
GC_12 = Coupling(name = 'GC_12', value = 'complex(0,1)*G**2', order = {'QCD':2})
"#;

const LORENTZ: &str = r#"
from object_library import all_lorentz, Lorentz
FFV1 = Lorentz(name = 'FFV1', spins = [2, 2, 3], structure = 'Gamma(3,2,1)')
VVV1 = Lorentz(name = 'VVV1', spins = [3, 3, 3],
              structure = 'P(1,3)*Metric(2,3) - P(1,2)*Metric(2,3) - P(2,3)*Metric(1,3) + P(2,1)*Metric(1,3) + P(3,2)*Metric(1,2) - P(3,1)*Metric(1,2)')
VVVV1 = Lorentz(name = 'VVVV1', spins = [3, 3, 3, 3],
               structure = 'Metric(1,4)*Metric(2,3) - Metric(1,3)*Metric(2,4)')
VVVV2 = Lorentz(name = 'VVVV2', spins = [3, 3, 3, 3],
               structure = 'Metric(1,4)*Metric(2,3) - Metric(1,2)*Metric(3,4)')
VVVV3 = Lorentz(name = 'VVVV3', spins = [3, 3, 3, 3],
               structure = 'Metric(1,3)*Metric(2,4) - Metric(1,2)*Metric(3,4)')
"#;

const QED_VERTICES: &str = r#"
from object_library import all_vertices, Vertex
from . import particles as P
from . import couplings as C
from . import lorentz as L
V_1 = Vertex(name = 'V_1', particles = [P.e__plus__, P.e__minus__, P.a],
             color = ['1'], lorentz = [L.FFV1], couplings = {(0,0):C.GC_3})
V_2 = Vertex(name = 'V_2', particles = [P.mu__plus__, P.mu__minus__, P.a],
             color = ['1'], lorentz = [L.FFV1], couplings = {(0,0):C.GC_3})
"#;

const QCD_VERTICES: &str = r#"
from object_library import all_vertices, Vertex
import particles as P
import couplings as C
import lorentz as L
V_1 = Vertex(name = 'V_1', particles = [P.u__tilde__, P.u, P.g],
             color = ['T(3,2,1)'], lorentz = [L.FFV1], couplings = {(0,0):C.GC_11})
V_2 = Vertex(name = 'V_2', particles = [P.g, P.g, P.g],
             color = ['f(1,2,3)'], lorentz = [L.VVV1], couplings = {(0,0):C.GC_10})
V_3 = Vertex(name = 'V_3', particles = [P.g, P.g, P.g, P.g],
             color = ['f(-1,1,2)*f(3,4,-1)', 'f(-1,1,3)*f(2,4,-1)', 'f(-1,1,4)*f(2,3,-1)'],
             lorentz = [L.VVVV1, L.VVVV2, L.VVVV3],
             couplings = {(0,0):C.GC_12, (1,1):C.GC_12, (2,2):C.GC_12})
"#;
