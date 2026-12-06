use num_rational::BigRational;

use super::super::{DiagramGenOptions, Model, Process, Spin, Statistics};
use super::UfoImportError;
use crate::amplitude::{AmplitudeError, AmplitudeOptions, tree_squared_amplitude};

#[test]
fn unsupported_vertex_keeps_topology_and_rejects_amplitude() {
    let imported = Model::from_ufo_sources(
        "right_fermion_current",
        [
            ("particles.py", PARTICLES),
            ("parameters.py", PARAMETERS),
            ("lorentz.py", RIGHT_CURRENT),
            ("couplings.py", COUPLINGS),
            ("vertices.py", VERTEX),
        ],
    )
    .unwrap();
    assert_eq!(imported.vertices()["V"].couplings[&(0, 0)], "GC");
    assert_eq!(
        imported.lorentz()["FFV"].structure,
        "Gamma(3,2,-1)*ProjP(-1,1)"
    );
    let [unsupported] = imported.report().unsupported() else {
        panic!("one unsupported vertex")
    };
    assert_eq!(unsupported.vertex, "V");
    let process = Process::new(imported.into_model(), ["e-", "e+"], ["e-", "e+"]);
    assert!(
        !process
            .generate_diagrams(0, &DiagramGenOptions::default())
            .is_empty()
    );
    assert!(matches!(
        tree_squared_amplitude(&process, &AmplitudeOptions::four_dimensional()),
        Err(AmplitudeError::UnsupportedLorentz(rule)) if rule.contains("unsupported_ufo_vertex")
    ));
}

#[test]
fn reports_invalid_coupling_slots_and_aliases() {
    for (replacement, expected) in [
        ("(0,1): GC", "Lorentz index is out of bounds"),
        ("(0,0): GC, (0,0): GC", "duplicate (color, Lorentz)"),
        ("(0,0): P.GC", "expected a reference to couplings.py"),
    ] {
        let malformed = VERTEX.replace("(0,0): GC", replacement);
        let error = Model::from_ufo_sources(
            "invalid",
            [
                ("particles.py", PARTICLES),
                ("parameters.py", PARAMETERS),
                ("lorentz.py", RIGHT_CURRENT),
                ("couplings.py", COUPLINGS),
                ("vertices.py", &malformed),
            ],
        )
        .unwrap_err();
        assert!(
            matches!(error, UfoImportError::Data { file: "vertices.py", message, .. } if message.contains(expected))
        );
    }
}

#[test]
fn generates_antiparticle_using_exact_charge_and_ghost_statistics() {
    let particles = r#"
from .object_library import (
    all_particles,  # object-library code is never read
    Particle as Field,
)
g = Field(name="gh", antiname="gh~", pdg_code=9000001, spin=-1, color=8, mass=0,
          charge=2/3, GhostNumber=1, texname=r"\eta", antitexname=r"\bar{\eta}")
gbar = g.anti()
"#;
    let imported = Model::from_ufo_sources("ghost", [("particles.py", particles)]).unwrap();
    let anti = &imported.particles()["gbar"];
    assert_eq!(anti.charge, Some(BigRational::new((-2).into(), 3.into())));
    assert_eq!(
        anti.quantum_numbers["GhostNumber"],
        BigRational::from_integer((-1).into())
    );
    assert_eq!(anti.texname.as_deref(), Some(r"\bar{\eta}"));
    let field = imported.model().particle("gh~").unwrap();
    assert_eq!(field.spin, Spin::Scalar);
    assert_eq!(field.statistics, Statistics::Fermion);
}

const PARTICLES: &str = r#"
from .parameters import ZERO as Z
a = Particle(name="a", antiname="a", pdg_code=22, spin=3, color=1, mass=Z)
e = Particle(name="e-", antiname="e+", pdg_code=11, spin=2, color=1, mass=Z)
ebar = e.anti()
"#;
const PARAMETERS: &str =
    r#"ZERO = Parameter(name="ZERO", nature="internal", type="real", value="0.0")"#;
const RIGHT_CURRENT: &str =
    r#"FFV = Lorentz(name="FFV", spins=[2,2,3], structure="Gamma(3,2,-1)*ProjP(-1,1)")"#;
const COUPLINGS: &str = r#"GC = Coupling(name="GC", value="complex(0,1)", order={"QED":1})"#;
const VERTEX: &str = r#"
from couplings import GC
from lorentz import FFV
import particles as P
V = Vertex(name="V", particles=[P.ebar, P.e, P.a], color=["1"], lorentz=[FFV], couplings={(0,0): GC})
"#;
