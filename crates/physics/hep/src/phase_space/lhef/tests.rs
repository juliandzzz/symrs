use super::*;
use crate::phase_space::{PhaseSpaceGenerator, Rambo};

const FIXTURE: &str = include_str!("fixture.lhe");

#[test]
fn reads_fixture_and_round_trips_nominal_records_only() {
    let (init, events) = read_lhef(FIXTURE).unwrap();
    assert_eq!(init.beam_ids, [2212, -2212]);
    assert_eq!(init.beam_energies, [6500.0, 4000.0]);
    assert_eq!(init.pdf_groups, [1, -1]);
    assert_eq!(init.pdf_ids, [260000, 260001]);
    assert_eq!(init.weight_strategy, -4);
    assert_eq!(
        init.processes,
        [
            LhefProcess {
                process_id: 7,
                cross_section: 2.5,
                cross_section_error: 0.125,
                max_weight: 3.0
            },
            LhefProcess {
                process_id: 8,
                cross_section: -0.5,
                cross_section_error: 0.001,
                max_weight: 2.0
            },
        ]
    );
    assert_eq!(
        events
            .iter()
            .map(|event| event.process_id)
            .collect::<Vec<_>>(),
        [7, 8]
    );
    let event = &events[0];
    assert_eq!(
        (event.weight, event.scale, event.alpha_qed, event.alpha_qcd),
        (-1.25, 50.0, 0.0075, 0.125)
    );
    assert_eq!(event.particles[0].status, LhefParticleStatus::Incoming);
    assert_eq!(event.particles[1].status, LhefParticleStatus::Intermediate);
    assert_eq!(
        event.particles[2],
        LhefParticle {
            pdg_id: -5,
            status: LhefParticleStatus::Outgoing,
            mothers: [2, 0],
            color: [0, 501],
            momentum: FourMomentum::new(13.0, [1.0, -2.0, 3.0]),
            mass: 4.5,
            lifetime: 0.25,
            spin: -0.5,
        }
    );
    let emitted = write_lhef(&init, &events).unwrap();
    assert_eq!(read_lhef(&emitted).unwrap(), (init, events));
    for metadata in [
        "<header>",
        "rwgt",
        "#",
        "scales",
        "generator",
        "example-note",
    ] {
        assert!(
            !emitted.contains(metadata),
            "unexpected metadata: {metadata}"
        );
    }
}

#[test]
fn rambo_event_preserves_mass_labels_and_four_momentum_after_round_trip() {
    let masses = [0.0, 3.25, 7.5];
    let point = Rambo::new(100.0, masses)
        .unwrap()
        .generate(&[
            0.21, 0.33, 0.41, 0.55, 0.64, 0.87, 0.92, 0.19, 0.42, 0.23, 0.73, 0.32,
        ])
        .unwrap();
    let incoming = [(11, 50.0), (-11, -50.0)].map(|(pdg_id, pz)| LhefParticle {
        pdg_id,
        status: LhefParticleStatus::Incoming,
        mothers: [0, 0],
        color: [0, 0],
        momentum: FourMomentum::new(50.0, [0.0, 0.0, pz]),
        mass: 0.0,
        lifetime: 0.0,
        spin: 9.0,
    });
    let outgoing = [(22, masses[0]), (13, masses[1]), (-13, masses[2])];
    let event = LhefEvent::from_phase_space_point(&point, incoming, &outgoing, 7).unwrap();
    let (init, _) = read_lhef(FIXTURE).unwrap();
    let (_, parsed) = read_lhef(&write_lhef(&init, &[event]).unwrap()).unwrap();
    let event = &parsed[0];
    assert_eq!(event.weight, point.weight());
    let total_out = event.particles[2..].iter().zip(outgoing).fold(
        FourMomentum::default(),
        |total, (particle, (pdg_id, mass))| {
            assert_eq!(particle.status, LhefParticleStatus::Outgoing);
            assert_eq!(particle.mothers, [1, 2]);
            assert_eq!(particle.pdg_id, pdg_id);
            assert_eq!(particle.mass, mass);
            assert!((particle.momentum.mass_squared() - mass * mass).abs() < 1e-10);
            total + particle.momentum
        },
    );
    let total_in = event.particles[0].momentum + event.particles[1].momentum;
    assert!((total_out.energy() - total_in.energy()).abs() < 1e-10);
    for (out, input) in total_out.spatial().into_iter().zip(total_in.spatial()) {
        assert!((out - input).abs() < 1e-10);
    }
    assert!(matches!(
        LhefEvent::from_phase_space_point(&point, incoming, &outgoing[..2], 7),
        Err(LhefError::OutgoingMultiplicity {
            expected: 3,
            found: 2
        })
    ));
}

#[test]
fn rejects_malformed_xml_and_invalid_numeric_records() {
    for (expected, old, new) in [
        ("version", "version='3.0'", "version='2.0'"),
        (
            "duplicate XML attribute",
            "version='3.0'",
            "version='3.0' version='3.0'",
        ),
        ("must be quoted", "version='3.0'", "version=3.0"),
        ("closing tag", "</rwgt>", "</clustering>"),
        (
            "closing tag",
            "</event>\n</LesHouchesEvents>",
            "</LesHouchesEvents>",
        ),
        (
            "unexpected LHEF structural tag",
            "\n</LesHouchesEvents>",
            "\n<init/></LesHouchesEvents>",
        ),
        (
            "groups are not supported",
            "<event>\n    3 7",
            "<eventgroup><event>\n    3 7",
        ),
        (
            "after </LesHouchesEvents>",
            "\n</LesHouchesEvents>",
            "\n</LesHouchesEvents><x/>",
        ),
        ("unknown XML entity", "QQ &amp; EW", "QQ &unknown; EW"),
        (
            "unsupported XML declaration",
            "<header>",
            "<!DOCTYPE test><header>",
        ),
        (
            "invalid double hyphen",
            "pretend <event>",
            "pretend -- <event>",
        ),
        ("invalid XML 1.0 character", "QQ", "\0"),
        (
            "missing required row",
            "3 7 -1.25",
            "9223372036854775807 7 -1.25",
        ),
        ("missing required row", "-4 2", "-4 3"),
        ("more than 2 particle rows", "3 7 -1.25", "2 7 -1.25"),
        ("expected 13 fields", "0.25 -0.5", "0.25 -0.5 0"),
        ("finite", "-1.25", "NaN"),
        ("finite", "13.0", "1e9999"),
        ("unsupported status", "-5 1", "-5 -2"),
        ("undeclared process ID", "3 7 -1.25", "3 99 -1.25"),
        ("invalid mothers", "-5 1 2 0", "-5 1 3 0"),
        (
            "unexpected record data after an extension",
            "</rwgt>",
            "</rwgt> 17",
        ),
    ] {
        assert_eq!(
            FIXTURE.matches(old).count(),
            1,
            "non-unique fixture anchor {old:?}"
        );
        let Err(error) = read_lhef(&FIXTURE.replacen(old, new, 1)) else {
            panic!("accepted malformed input after {old:?} -> {new:?}");
        };
        assert!(
            error.to_string().contains(expected),
            "{old:?} -> {new:?}: {error}"
        );
    }
}

#[test]
fn writer_rejects_invalid_typed_records() {
    let (mut init, mut events) = read_lhef(FIXTURE).unwrap();
    events[0].particles[2].momentum = FourMomentum::new(f64::NAN, [0.0; 3]);
    assert!(
        write_lhef(&init, &events)
            .unwrap_err()
            .to_string()
            .contains("must be finite")
    );
    init.processes[0].process_id = init.processes[1].process_id;
    assert!(
        write_lhef(&init, &[])
            .unwrap_err()
            .to_string()
            .contains("duplicate process ID")
    );
}
