//! Les Houches Event File 3.0 initialization and individual event records.

mod xml;

use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt::Write as _;
use std::str::FromStr;

use thiserror::Error;

use super::{FourMomentum, PhaseSpacePoint};
use xml::{Start, Token, Xml, is_space};

/// Beam and process data from the `HEPRUP` block.
#[derive(Clone, Debug, PartialEq)]
pub struct LhefInit {
    /// PDG IDs of the two beams (`IDBMUP`).
    pub beam_ids: [i32; 2],
    /// Beam energies in GeV (`EBMUP`).
    pub beam_energies: [f64; 2],
    /// Beam PDF author group IDs (`PDFGUP`).
    pub pdf_groups: [i32; 2],
    /// Beam PDF set IDs (`PDFSUP`).
    pub pdf_ids: [i32; 2],
    /// LHA event weight strategy (`IDWTUP`).
    pub weight_strategy: i32,
    /// Subprocesses in file order.
    pub processes: Vec<LhefProcess>,
}

/// A subprocess listed in the initialization block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LhefProcess {
    /// Subprocess ID (`LPRUP`).
    pub process_id: i32,
    /// Cross section in pb (`XSECUP`).
    pub cross_section: f64,
    /// Cross section uncertainty in pb (`XERRUP`).
    pub cross_section_error: f64,
    /// Maximum event weight (`XMAXUP`).
    pub max_weight: f64,
}

/// The particle statuses supported by this LHEF codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum LhefParticleStatus {
    /// Incoming particle.
    Incoming = -1,
    /// Outgoing final-state particle.
    Outgoing = 1,
    /// Intermediate resonance whose mass should be preserved.
    Intermediate = 2,
}

impl TryFrom<i32> for LhefParticleStatus {
    type Error = LhefError;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            -1 => Ok(Self::Incoming),
            1 => Ok(Self::Outgoing),
            2 => Ok(Self::Intermediate),
            _ => Err(invalid(
                "particle",
                format!("unsupported status {value}; expected -1, 1, or 2"),
            )),
        }
    }
}

/// A particle listed in an event block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LhefParticle {
    /// PDG particle ID (`IDUP`).
    pub pdg_id: i32,
    /// Event-record status (`ISTUP`).
    pub status: LhefParticleStatus,
    /// First/last mother row numbers, one-based, or zero if absent (`MOTHUP`).
    pub mothers: [usize; 2],
    /// Color and anticolor line tags, zero if absent (`ICOLUP`).
    pub color: [i32; 2],
    /// Four-momentum in GeV; serialized in `(px, py, pz, E)` order (`PUP`).
    pub momentum: FourMomentum,
    /// Mass field in GeV, kept independently of the four-momentum (`PUP(5)`).
    pub mass: f64,
    /// Invariant lifetime in mm (`VTIMUP`).
    pub lifetime: f64,
    /// Cosine of the spin angle, or 9 if unknown (`SPINUP`).
    pub spin: f64,
}

/// One `HEPEUP` event, with particles in wire order.
#[derive(Clone, Debug, PartialEq)]
pub struct LhefEvent {
    /// Subprocess ID (`IDPRUP`).
    pub process_id: i32,
    /// Nominal event weight in the convention of the initialization block (`XWGTUP`).
    pub weight: f64,
    /// Event scale in GeV (`SCALUP`).
    pub scale: f64,
    /// QED coupling (`AQEDUP`).
    pub alpha_qed: f64,
    /// QCD coupling (`AQCDUP`).
    pub alpha_qcd: f64,
    /// All particle rows, including any incoming or intermediate particles.
    pub particles: Vec<LhefParticle>,
}

impl LhefEvent {
    /// Builds a scattering event with two supplied incoming particles and one
    /// `(PDG ID, mass in GeV)` label per outgoing momentum, in point order.
    ///
    /// Outgoing mothers are rows 1 and 2, with no color tags, zero lifetime,
    /// and unknown spin. The scale and couplings are unspecified (`-1`). The
    /// event weight is the raw phase-space weight, not a cross section. The
    /// caller supplies incoming momenta in the same frame and units as `point`
    /// and is responsible for conservation, on-shell masses and weight normalization.
    ///
    /// # Errors
    /// Returns an error for a label count mismatch, invalid outgoing masses,
    /// or incoming particles without status -1, with mothers, or with nonfinite data.
    pub fn from_phase_space_point(
        point: &PhaseSpacePoint,
        incoming: [LhefParticle; 2],
        outgoing: &[(i32, f64)],
        process_id: i32,
    ) -> Result<Self, LhefError> {
        if outgoing.len() != point.momenta().len() {
            return Err(LhefError::OutgoingMultiplicity {
                expected: point.momenta().len(),
                found: outgoing.len(),
            });
        }
        for particle in &incoming {
            if particle.status != LhefParticleStatus::Incoming || particle.mothers != [0, 0] {
                return Err(invalid(
                    "particle",
                    "incoming particles must have status -1 and no mothers",
                ));
            }
            validate_particle_numbers(particle)?;
        }
        if outgoing
            .iter()
            .any(|&(_, mass)| !mass.is_finite() || mass < 0.0)
        {
            return Err(invalid(
                "particle",
                "outgoing masses must be finite and nonnegative",
            ));
        }
        let mut particles = Vec::with_capacity(point.momenta().len() + 2);
        particles.extend(incoming);
        particles.extend(point.momenta().iter().zip(outgoing).map(
            |(&momentum, &(pdg_id, mass))| LhefParticle {
                pdg_id,
                status: LhefParticleStatus::Outgoing,
                mothers: [1, 2],
                color: [0; 2],
                momentum,
                mass,
                lifetime: 0.0,
                spin: 9.0,
            },
        ));
        Ok(Self {
            process_id,
            weight: point.weight(),
            scale: -1.0,
            alpha_qed: -1.0,
            alpha_qcd: -1.0,
            particles,
        })
    }
}

/// An invalid LHEF document, record, or phase-space conversion.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum LhefError {
    /// Malformed or unsupported XML envelope.
    #[error("LHEF XML at byte {byte}: {message}")]
    Xml {
        /// Zero-based UTF-8 byte offset.
        byte: usize,
        /// Syntax or structural error.
        message: &'static str,
    },
    /// Invalid initialization, event, or particle data.
    #[error("invalid LHEF {record}: {reason}")]
    InvalidRecord {
        /// Record kind.
        record: &'static str,
        /// Reason for rejection.
        reason: String,
    },
    /// The caller did not label every outgoing momentum exactly once.
    #[error("expected {expected} LHEF outgoing labels, found {found}")]
    OutgoingMultiplicity {
        /// Number of momenta in the point.
        expected: usize,
        /// Number of supplied labels.
        found: usize,
    },
}

/// Reads the nominal initialization and individual event records of a UTF-8
/// LHEF 3.0 document, in order.
///
/// An optional XML header, XML comments, `#` comments in record blocks, and
/// well-formed extension elements (including alternate weights, scales, and
/// generators) are accepted but **not retained**. Extension elements can
/// appear after mandatory rows in a block or after `init` at the root.
/// Extra attributes are ignored; structural tags use literal, unprefixed
/// names. Grouped events are not supported and are rejected rather than
/// discarded. This is not a general XML reader: it does not support DTDs or
/// processing instructions other than an optional UTF-8 XML 1.0 declaration.
///
/// # Errors
/// Rejects malformed XML, other LHEF versions, missing or misordered blocks,
/// unsupported event groups and invalid records (including nonfinite data).
pub fn read_lhef(text: &str) -> Result<(LhefInit, Vec<LhefEvent>), LhefError> {
    let mut xml = Xml::new(text)?;
    xml.declaration()?;
    let Some(Token::Start(root)) = xml.next_in_layout()? else {
        return Err(xml.error("expected <LesHouchesEvents version=\"3.0\">"));
    };
    if root.name != "LesHouchesEvents" || root.empty || root.attribute("version") != Some("3.0") {
        return Err(xml.error("expected <LesHouchesEvents version=\"3.0\">"));
    }
    let mut child = xml.next_in_layout()?;
    if let Some(Token::Start(header)) = &child
        && header.name == "header"
    {
        skip_metadata(&mut xml, header)?;
        child = xml.next_in_layout()?;
    }
    let Some(Token::Start(init)) = child else {
        return Err(xml.error("expected <init> after the optional header"));
    };
    if init.name != "init" || init.empty {
        return Err(xml.error("expected <init> after the optional header"));
    }
    let init = parse_init(&record_content(&mut xml, "init")?)?;
    let process_ids = validate_init(&init)?;
    let mut events = Vec::new();
    loop {
        match xml.next_in_layout()? {
            Some(Token::Start(event)) if event.name == "event" && !event.empty => {
                let event = parse_event(&record_content(&mut xml, "event")?)?;
                validate_event(&event, &process_ids)?;
                events.push(event);
            }
            Some(Token::Start(tag)) => {
                reject_structural_metadata(&xml, tag.name)?;
                skip_metadata(&mut xml, &tag)?;
            }
            Some(Token::End("LesHouchesEvents")) => break,
            _ => return Err(xml.error("expected an event, extension, or </LesHouchesEvents>")),
        }
    }
    if xml.next_in_layout()?.is_some() {
        return Err(xml.error("unexpected content after </LesHouchesEvents>"));
    }
    Ok((init, events))
}

/// Writes a UTF-8 LHEF 3.0 document with nominal records only.
///
/// Float fields are serialized with round-trip precision. No header or
/// extensions are generated. Counts are inferred from the provided vectors.
///
/// # Errors
/// Rejects unsupported weight strategies, duplicate initialization process
/// IDs, undeclared event process IDs, invalid mother references and
/// nonfinite or otherwise invalid record fields.
pub fn write_lhef(init: &LhefInit, events: &[LhefEvent]) -> Result<String, LhefError> {
    let process_ids = validate_init(init)?;
    let mut document = String::from("<LesHouchesEvents version=\"3.0\">\n<init>\n");
    let [beam1, beam2] = init.beam_ids;
    let [energy1, energy2] = init.beam_energies;
    let [group1, group2] = init.pdf_groups;
    let [pdf1, pdf2] = init.pdf_ids;
    writeln!(
        document,
        "{beam1} {beam2} {energy1:e} {energy2:e} {group1} {group2} {pdf1} {pdf2} {} {}",
        init.weight_strategy,
        init.processes.len()
    )
    .expect("writing to a String is infallible");
    for process in &init.processes {
        writeln!(
            document,
            "{:e} {:e} {:e} {}",
            process.cross_section,
            process.cross_section_error,
            process.max_weight,
            process.process_id
        )
        .expect("writing to a String is infallible");
    }
    document.push_str("</init>\n");
    for event in events {
        validate_event(event, &process_ids)?;
        write_event(&mut document, event);
    }
    document.push_str("</LesHouchesEvents>\n");
    Ok(document)
}

fn write_event(document: &mut String, event: &LhefEvent) {
    writeln!(
        document,
        "<event>\n{} {} {:e} {:e} {:e} {:e}",
        event.particles.len(),
        event.process_id,
        event.weight,
        event.scale,
        event.alpha_qed,
        event.alpha_qcd
    )
    .expect("writing to a String is infallible");
    for particle in &event.particles {
        let [m1, m2] = particle.mothers;
        let [c1, c2] = particle.color;
        let [px, py, pz] = particle.momentum.spatial();
        writeln!(
            document,
            "{} {} {m1} {m2} {c1} {c2} {px:e} {py:e} {pz:e} {:e} {:e} {:e} {:e}",
            particle.pdg_id,
            particle.status as i32,
            particle.momentum.energy(),
            particle.mass,
            particle.lifetime,
            particle.spin
        )
        .expect("writing to a String is infallible");
    }
    document.push_str("</event>\n");
}

fn record_content<'a>(xml: &mut Xml<'a>, end: &str) -> Result<Cow<'a, str>, LhefError> {
    let mut content = Cow::Borrowed("");
    let mut extensions = false;
    loop {
        match xml.next()? {
            Some(Token::Text(text) | Token::Cdata(text)) => {
                if extensions {
                    if record_lines(&text).next().is_some() {
                        return Err(xml.error("unexpected record data after an extension"));
                    }
                } else if content.is_empty() {
                    content = text;
                } else {
                    content.to_mut().push_str(&text);
                }
            }
            Some(Token::Start(tag)) => {
                reject_structural_metadata(xml, tag.name)?;
                skip_metadata(xml, &tag)?;
                extensions = true;
            }
            Some(Token::End(name)) if name == end => return Ok(content),
            _ => return Err(xml.error("missing or mismatched record closing tag")),
        }
    }
}

fn skip_metadata<'a>(xml: &mut Xml<'a>, start: &Start<'a>) -> Result<(), LhefError> {
    if start.empty {
        return Ok(());
    }
    let mut open = vec![start.name];
    loop {
        match xml.next()? {
            Some(Token::Start(tag)) => {
                reject_structural_metadata(xml, tag.name)?;
                if !tag.empty {
                    open.push(tag.name);
                }
            }
            Some(Token::End(name)) if Some(name) == open.pop() => {
                if open.is_empty() {
                    return Ok(());
                }
            }
            Some(Token::Text(..) | Token::Cdata(_)) => {}
            _ => return Err(xml.error("missing or mismatched metadata closing tag")),
        }
    }
}

fn reject_structural_metadata(xml: &Xml<'_>, name: &str) -> Result<(), LhefError> {
    match name {
        "eventgroup" => Err(xml.error("LHEF event groups are not supported")),
        "LesHouchesEvents" | "header" | "init" | "event" => {
            Err(xml.error("unexpected LHEF structural tag"))
        }
        _ => Ok(()),
    }
}

fn parse_init(content: &str) -> Result<LhefInit, LhefError> {
    let mut rows = record_lines(content);
    let [b1, b2, e1, e2, g1, g2, p1, p2, strategy, count] = fields(rows.next(), "init")?;
    let processes = parse_rows(
        &mut rows,
        count,
        "init",
        "process",
        |[xsec, error, max, id]| {
            Ok(LhefProcess {
                process_id: integer(id, "process", "LPRUP")?,
                cross_section: float(xsec, "process", "XSECUP")?,
                cross_section_error: float(error, "process", "XERRUP")?,
                max_weight: float(max, "process", "XMAXUP")?,
            })
        },
    )?;
    Ok(LhefInit {
        beam_ids: [
            integer(b1, "init", "IDBMUP(1)")?,
            integer(b2, "init", "IDBMUP(2)")?,
        ],
        beam_energies: [
            float(e1, "init", "EBMUP(1)")?,
            float(e2, "init", "EBMUP(2)")?,
        ],
        pdf_groups: [
            integer(g1, "init", "PDFGUP(1)")?,
            integer(g2, "init", "PDFGUP(2)")?,
        ],
        pdf_ids: [
            integer(p1, "init", "PDFSUP(1)")?,
            integer(p2, "init", "PDFSUP(2)")?,
        ],
        weight_strategy: integer(strategy, "init", "IDWTUP")?,
        processes,
    })
}

fn parse_event(content: &str) -> Result<LhefEvent, LhefError> {
    let mut rows = record_lines(content);
    let [count, id, weight, scale, qed, qcd] = fields(rows.next(), "event")?;
    Ok(LhefEvent {
        process_id: integer(id, "event", "IDPRUP")?,
        weight: float(weight, "event", "XWGTUP")?,
        scale: float(scale, "event", "SCALUP")?,
        alpha_qed: float(qed, "event", "AQEDUP")?,
        alpha_qcd: float(qcd, "event", "AQCDUP")?,
        particles: parse_rows(&mut rows, count, "event", "particle", parse_particle)?,
    })
}

fn parse_particle(
    [id, status, m1, m2, c1, c2, px, py, pz, e, m, lifetime, spin]: [&str; 13],
) -> Result<LhefParticle, LhefError> {
    Ok(LhefParticle {
        pdg_id: integer(id, "particle", "IDUP")?,
        status: LhefParticleStatus::try_from(integer::<i32>(status, "particle", "ISTUP")?)?,
        mothers: [
            integer(m1, "particle", "MOTHUP(1)")?,
            integer(m2, "particle", "MOTHUP(2)")?,
        ],
        color: [
            integer(c1, "particle", "ICOLUP(1)")?,
            integer(c2, "particle", "ICOLUP(2)")?,
        ],
        momentum: FourMomentum::new(
            float(e, "particle", "PUP(4)")?,
            [
                float(px, "particle", "PUP(1)")?,
                float(py, "particle", "PUP(2)")?,
                float(pz, "particle", "PUP(3)")?,
            ],
        ),
        mass: float(m, "particle", "PUP(5)")?,
        lifetime: float(lifetime, "particle", "VTIMUP")?,
        spin: float(spin, "particle", "SPINUP")?,
    })
}

fn parse_rows<'a, T, const N: usize>(
    rows: &mut impl Iterator<Item = &'a str>,
    count: &str,
    block: &'static str,
    record: &'static str,
    parse: impl Fn([&'a str; N]) -> Result<T, LhefError>,
) -> Result<Vec<T>, LhefError> {
    let count = integer::<usize>(count, block, "row count")?;
    let mut parsed = Vec::new();
    for _ in 0..count {
        parsed.push(parse(fields(rows.next(), record)?)?);
    }
    if rows.next().is_some() {
        return Err(invalid(block, format!("more than {count} {record} rows")));
    }
    Ok(parsed)
}

fn record_lines(content: &str) -> impl Iterator<Item = &str> {
    content.split(['\n', '\r']).filter_map(|line| {
        let body = line
            .split_once('#')
            .map_or(line, |(body, _)| body)
            .trim_matches(is_space);
        (!body.is_empty()).then_some(body)
    })
}

fn fields<'a, const N: usize>(
    row: Option<&'a str>,
    record: &'static str,
) -> Result<[&'a str; N], LhefError> {
    let row = row.ok_or_else(|| invalid(record, "missing required row"))?;
    let mut values = row.split(is_space).filter(|value| !value.is_empty());
    let mut result = [""; N];
    for field in &mut result {
        *field = values
            .next()
            .ok_or_else(|| invalid(record, format!("expected {N} fields")))?;
    }
    if values.next().is_some() {
        return Err(invalid(record, format!("expected {N} fields")));
    }
    Ok(result)
}

fn integer<T: FromStr>(token: &str, record: &'static str, field: &str) -> Result<T, LhefError> {
    token
        .parse()
        .map_err(|_| invalid(record, format!("{field} is not a valid integer: {token:?}")))
}

fn float(token: &str, record: &'static str, field: &str) -> Result<f64, LhefError> {
    // Fortran generators also use D exponents in HEPRUP/HEPEUP records.
    let parsed = if token.contains(['D', 'd']) {
        token.replace(['D', 'd'], "e").parse()
    } else {
        token.parse()
    };
    parsed.map_err(|_| {
        invalid(
            record,
            format!("{field} is not a valid real number: {token:?}"),
        )
    })
}

fn validate_init(init: &LhefInit) -> Result<HashSet<i32>, LhefError> {
    if !matches!(init.weight_strategy, -4..=-1 | 1..=4) {
        return Err(invalid("init", "IDWTUP must be one of ±1, ±2, ±3, or ±4"));
    }
    if init
        .beam_energies
        .iter()
        .any(|&energy| !energy.is_finite() || energy < 0.0)
    {
        return Err(invalid(
            "init",
            "beam energies must be finite and nonnegative",
        ));
    }
    let mut ids = HashSet::with_capacity(init.processes.len());
    for process in &init.processes {
        if !ids.insert(process.process_id) {
            return Err(invalid(
                "init",
                format!("duplicate process ID {}", process.process_id),
            ));
        }
        if [
            process.cross_section,
            process.cross_section_error,
            process.max_weight,
        ]
        .iter()
        .any(|x| !x.is_finite())
            || process.cross_section_error < 0.0
        {
            return Err(invalid(
                "process",
                "cross section and weights must be finite and the uncertainty nonnegative",
            ));
        }
    }
    Ok(ids)
}

fn validate_event(event: &LhefEvent, processes: &HashSet<i32>) -> Result<(), LhefError> {
    if !processes.contains(&event.process_id) {
        return Err(invalid(
            "event",
            format!("undeclared process ID {}", event.process_id),
        ));
    }
    if [event.weight, event.scale, event.alpha_qed, event.alpha_qcd]
        .iter()
        .any(|x| !x.is_finite())
    {
        return Err(invalid(
            "event",
            "weight, scale, and couplings must be finite",
        ));
    }
    for (preceding_rows, particle) in event.particles.iter().enumerate() {
        let [first, last] = particle.mothers;
        if first.max(last) > preceding_rows || (last != 0 && (first == 0 || first > last)) {
            return Err(invalid(
                "particle",
                format!("invalid mothers for row {}", preceding_rows + 1),
            ));
        }
        validate_particle_numbers(particle)?;
    }
    Ok(())
}

fn validate_particle_numbers(particle: &LhefParticle) -> Result<(), LhefError> {
    let [px, py, pz] = particle.momentum.spatial();
    let e = particle.momentum.energy();
    if [
        px,
        py,
        pz,
        e,
        particle.mass,
        particle.lifetime,
        particle.spin,
    ]
    .iter()
    .any(|x| !x.is_finite())
    {
        return Err(invalid(
            "particle",
            "momentum, mass, lifetime, and spin must be finite",
        ));
    }
    Ok(())
}

fn invalid(record: &'static str, reason: impl Into<String>) -> LhefError {
    LhefError::InvalidRecord {
        record,
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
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
}
