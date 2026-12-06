//! Exact tensor interchange with PyZX’s Quantomatic and version 2 graph formats.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{Arguments, Write as _};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{ExactConstant, Expr, ExprView};
use thiserror::Error;

use super::{EdgeKind, Phase, SpiderColor, VertexId, ZxDiagram, ZxError};

mod json;

use json::{Json, SyntaxError};

type Object<'a> = BTreeMap<String, Json<'a>>;

/// Failure to read or faithfully represent a PyZX JSON diagram.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PyzxError {
    #[error("invalid JSON at byte {offset}: {reason}")]
    Json { offset: usize, reason: &'static str },
    #[error("invalid PyZX graph: {0}")]
    Schema(String),
    #[error("unsupported PyZX data: {0}")]
    Unsupported(&'static str),
    #[error(transparent)]
    Diagram(#[from] ZxError),
}

impl ZxDiagram {
    /// Exports a Quantomatic JSON graph with exact rational multiples of π and the full scalar.
    ///
    /// PyZX 0.10.6 and 0.10.7 read this legacy format; releases that require version 2 cannot.
    ///
    /// # Panics
    /// Panics if the diagram has a dangling boundary, domain conditions, or a phase that
    /// is not a rational multiple of π. Use [`Self::try_to_pyzx_json`] for arbitrary diagrams.
    pub fn to_pyzx_json(&self) -> String {
        self.try_to_pyzx_json()
            .expect("diagram must be representable in PyZX JSON")
    }

    /// Checked variant of [`Self::to_pyzx_json`].
    ///
    /// # Errors
    /// Returns an error for dangling boundaries, domain conditions, and non-rational-π phases.
    pub fn try_to_pyzx_json(&self) -> Result<String, PyzxError> {
        if !self.conditions.is_empty() {
            return Err(PyzxError::Unsupported("diagram domain conditions"));
        }
        self.check_connected_ports()?;
        self.encode_quantomatic()
    }

    /// Imports a Quantomatic or PyZX version 2 JSON graph, preserving the ordered ports,
    /// exact rational-π phases and scalar. Layout, names, and display metadata are not retained.
    /// Corresponding port indices are preserved; PyZX matrices use big-endian axis
    /// flattening whereas [`Self::to_matrix`] uses little-endian port bits.
    ///
    /// # Errors
    /// Returns an error for malformed graphs, unsupported nodes, edges, phases or scalar
    /// factors, or graphs outside the native ZX size limits.
    pub fn from_pyzx_json(json: &str) -> Result<Self, PyzxError> {
        let value = json::parse(json)?;
        let doc = value.object("graph")?;
        let graph = match doc.get("version") {
            None => decode_quantomatic(doc)?,
            Some(Json::Number("2")) => decode_v2(doc)?,
            Some(_) => return Err(PyzxError::Unsupported("graph format version")),
        };
        let mut diagram = Self::new(graph.inputs, graph.outputs)?;
        for (color, phase) in graph.spiders {
            diagram.add_pi_spider(color, phase)?;
        }
        for (a, b, kind) in graph.edges {
            diagram.connect(VertexId(a), VertexId(b), kind)?;
        }
        diagram.check_connected_ports()?;
        if let Some(scalar) = doc.get("scalar") {
            diagram.decode_scalar(scalar)?;
        }
        Ok(diagram)
    }

    fn check_connected_ports(&self) -> Result<(), ZxError> {
        let mut connected = vec![false; self.boundary_count()];
        for edge in &self.edges {
            for id in edge.vertices {
                if let Some(seen) = connected.get_mut(id.0) {
                    *seen = true;
                }
            }
        }
        if let Some(id) = connected.iter().position(|seen| !seen) {
            return Err(ZxError::BoundaryDegree(VertexId(id)));
        }
        Ok(())
    }

    fn encode_quantomatic(&self) -> Result<String, PyzxError> {
        let input_caps: BTreeSet<_> = self
            .edges
            .iter()
            .filter(|edge| edge.vertices[1].0 < self.inputs)
            .flat_map(|edge| edge.vertices)
            .collect();
        let mut json = String::from(r#"{"wire_vertices":{"#);
        let mut wire = 0;
        for (port, width, row) in [
            ("input", self.inputs, 0),
            ("output", self.outputs, self.capacity() as i32 + 1),
        ] {
            for index in 0..width {
                let id = wire;
                // PyZX inserts its synthetic Z vertices at row -1. Its row-ordered
                // tensor evaluator needs cap inputs to precede those vertices.
                let row = if input_caps.contains(&VertexId(id)) {
                    -2
                } else {
                    row
                };
                append_item(
                    &mut json,
                    &mut wire,
                    format_args!(
                        r#""b{id}":{{"annotation":{{"boundary":true,"coord":[{row},-{index}],"{port}":{index}}}}}"#
                    ),
                );
            }
        }
        json.push_str(r#"},"node_vertices":{"#);
        let mut nodes = 0;
        for (id, spider) in self.active_spiders() {
            let color = match spider.color {
                SpiderColor::Z => "Z",
                SpiderColor::X => "X",
            };
            let phase = exact_turns(&spider.phase)?;
            append_item(
                &mut json,
                &mut nodes,
                format_args!(
                    r#""s{}":{{"annotation":{{"coord":[{},0]}},"data":{{"type":"{color}","value":"{phase}"}}}}"#,
                    id.0,
                    id.0 + 1,
                ),
            );
        }
        let mut edges = String::new();
        let mut wire_count = 0;
        for (index, edge) in self.edges.iter().enumerate() {
            let [source, target] = edge.vertices;
            let kind = usize::from(edge.kind == EdgeKind::Hadamard);
            // The legacy PyZX simple backend drops the normalization of a direct
            // Hadamard self-loop; its row-ordered evaluator skips direct input caps.
            let extra = if (edge.is_loop() && kind == 1) || target.0 < self.inputs {
                2
            } else {
                0
            };
            let mut last = self.quantomatic_name(source);
            for step in 0..(kind + extra) {
                let name = format!("h{index}_{step}");
                append_item(
                    &mut json,
                    &mut nodes,
                    format_args!(
                        r#""{name}":{{"annotation":{{"coord":[1,0]}},"data":{{"type":"hadamard","is_edge":"true"}}}}"#
                    ),
                );
                append_edge(&mut edges, &mut wire_count, &last, &name);
                last = name;
            }
            append_edge(
                &mut edges,
                &mut wire_count,
                &last,
                &self.quantomatic_name(target),
            );
        }
        let phase = exact_turns(&self.scalar.phase)?;
        write!(
            json,
            r#"}},"undir_edges":{{{edges}}},"scalar":{{"power2":{},"phase":"{phase}"}}}}"#,
            self.scalar.exponent
        )
        .expect("writing JSON to a String is infallible");
        Ok(json)
    }

    fn quantomatic_name(&self, id: VertexId) -> String {
        let prefix = if self.is_boundary(id) { 'b' } else { 's' };
        format!("{prefix}{}", id.0)
    }

    fn decode_scalar(&mut self, value: &Json<'_>) -> Result<(), PyzxError> {
        let encoded;
        let value = if let Json::String(text) = value {
            encoded = json::parse(text)?;
            &encoded
        } else {
            value
        };
        let scalar = value.object("scalar")?;
        check_fields(
            scalar,
            &[
                "power2",
                "phase",
                "floatfactor",
                "phasenodes",
                "sum_of_phases",
                "is_zero",
                "is_unknown",
            ],
        )?;
        if matches!(scalar.get("is_unknown"), Some(value) if !matches!(value, Json::Bool(false))) {
            return Err(PyzxError::Unsupported("unknown scalar"));
        }
        if scalar.contains_key("floatfactor") {
            return Err(PyzxError::Unsupported("floating-point scalar factor"));
        }
        require_empty(scalar, "sum_of_phases")?;
        let exponent = field(scalar, "power2")?
            .number("power2")?
            .parse()
            .map_err(|_| schema("scalar power2 must be an integer in i32 range"))?;
        let phase = read_turns(field(scalar, "phase")?)?;
        self.scalar.multiply(exponent, &phase_from_turns(phase)?)?;
        for factor in optional_array(scalar, "phasenodes")? {
            // A PyZX phase node is the scalar tensor 1 + exp(iπp).
            self.add_pi_spider(SpiderColor::Z, read_turns(factor)?)?;
        }
        if optional_bool(scalar, "is_zero")? {
            self.add_pi_spider(SpiderColor::Z, BigRational::one())?;
        }
        Ok(())
    }
}

fn append_item(output: &mut String, count: &mut usize, args: Arguments<'_>) {
    if *count > 0 {
        output.push(',');
    }
    output
        .write_fmt(args)
        .expect("writing JSON to a String is infallible");
    *count += 1;
}

fn append_edge(output: &mut String, count: &mut usize, source: &str, target: &str) {
    let id = *count;
    append_item(
        output,
        count,
        format_args!(r#""e{id}":{{"src":"{source}","tgt":"{target}"}}"#),
    );
}

#[derive(Default)]
struct GraphData {
    inputs: usize,
    outputs: usize,
    spiders: Vec<(SpiderColor, BigRational)>,
    edges: Vec<(usize, usize, EdgeKind)>,
}

impl GraphData {
    fn push_spider(&mut self, color: SpiderColor, phase: BigRational) -> usize {
        let id = self.inputs + self.outputs + self.spiders.len();
        self.spiders.push((color, phase));
        id
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QuantomaticEndpoint {
    Vertex(usize),
    Hadamard(usize),
}

fn decode_quantomatic(doc: &Object<'_>) -> Result<GraphData, PyzxError> {
    use QuantomaticEndpoint::{Hadamard, Vertex};
    check_fields(
        doc,
        &[
            "wire_vertices",
            "node_vertices",
            "undir_edges",
            "scalar",
            "variable_types",
            "bang_boxes",
            "dir_edges",
            "annotation",
        ],
    )?;
    require_empty(doc, "bang_boxes")?;
    require_empty(doc, "dir_edges")?;
    let empty = Object::new();
    let get_map = |key| doc.get(key).map_or(Ok(&empty), |value| value.object(key));
    let wires = get_map("wire_vertices")?;
    let nodes = get_map("node_vertices")?;
    let edges = get_map("undir_edges")?;
    if !(doc.contains_key("wire_vertices")
        || doc.contains_key("node_vertices")
        || doc.contains_key("undir_edges"))
    {
        return Err(schema("expected a Quantomatic graph or a version 2 graph"));
    }
    let (inputs, outputs) = quantomatic_ports(wires)?;
    let mut graph = GraphData {
        inputs: inputs.len(),
        outputs: outputs.len(),
        ..GraphData::default()
    };
    let mut names: BTreeMap<_, _> = inputs
        .into_iter()
        .chain(outputs)
        .enumerate()
        .map(|(index, name)| (name, Vertex(index)))
        .collect();
    let mut hadamards = Vec::new();
    for (name, value) in nodes {
        let node = value.object("node vertex")?;
        check_fields(node, &["annotation", "data"])?;
        let annotation = field(node, "annotation")?.object("node annotation")?;
        check_position(field(annotation, "coord")?)?;
        let data = node
            .get("data")
            .map_or(Ok(&empty), |value| value.object("node data"))?;
        check_fields(data, &["type", "value", "ground", "is_edge"])?;
        if optional_bool(data, "ground")? {
            return Err(PyzxError::Unsupported("grounded vertex"));
        }
        let ty = data
            .get("type")
            .map_or(Ok("Z"), |value| value.string("node type"))?;
        let id = match ty {
            "Z" | "X" => {
                if data.contains_key("is_edge") {
                    return Err(schema("unexpected is_edge on a spider"));
                }
                let color = if ty == "Z" {
                    SpiderColor::Z
                } else {
                    SpiderColor::X
                };
                Vertex(graph.push_spider(color, optional_turns(data, "value")?))
            }
            "hadamard" if matches!(data.get("is_edge"), Some(Json::String(flag)) if flag == "true") =>
            {
                if !optional_turns(data, "value")?.is_zero() || annotation.contains_key("label") {
                    return Err(PyzxError::Unsupported("labelled Hadamard edge placeholder"));
                }
                let index = hadamards.len();
                hadamards.push(Vec::new());
                Hadamard(index)
            }
            _ => {
                return Err(PyzxError::Unsupported(
                    "vertex type other than a Z/X spider or Hadamard edge placeholder",
                ));
            }
        };
        if names.insert(name, id).is_some() {
            return Err(schema(format!("duplicate vertex {name:?}")));
        }
    }
    for edge in edges.values() {
        let edge = edge.object("undirected edge")?;
        check_fields(edge, &["src", "tgt", "type", "annotation"])?;
        if edge.contains_key("type") {
            return Err(PyzxError::Unsupported("typed Quantomatic wire"));
        }
        let endpoint = |key| {
            let name = field(edge, key)?.string(key)?;
            names
                .get(name)
                .copied()
                .ok_or_else(|| schema(format!("edge references unknown vertex {name:?}")))
        };
        match (endpoint("src")?, endpoint("tgt")?) {
            (Vertex(a), Vertex(b)) => graph.edges.push((a, b, EdgeKind::Plain)),
            (Hadamard(a), Hadamard(b)) => {
                hadamards[a].push(Hadamard(b));
                hadamards[b].push(Hadamard(a));
            }
            (Hadamard(a), Vertex(b)) | (Vertex(b), Hadamard(a)) => hadamards[a].push(Vertex(b)),
        }
    }
    connect_hadamard_paths(&mut graph.edges, &hadamards)?;
    Ok(graph)
}

fn quantomatic_ports<'a>(wires: &'a Object<'_>) -> Result<(Vec<&'a str>, Vec<&'a str>), PyzxError> {
    let mut inputs = BTreeMap::new();
    let mut outputs = BTreeMap::new();
    for (name, value) in wires {
        let wire = value.object("wire vertex")?;
        check_fields(wire, &["annotation"])?;
        let annotation = field(wire, "annotation")?.object("wire annotation")?;
        check_position(field(annotation, "coord")?)?;
        let (ports, index) = match (annotation.get("input"), annotation.get("output")) {
            (Some(index), None) => (&mut inputs, index),
            (None, Some(index)) => (&mut outputs, index),
            _ => {
                return Err(schema(format!(
                    "wire vertex {name:?} must be either an input or an output"
                )));
            }
        };
        if ports
            .insert(index.id("boundary port index")?, name.as_str())
            .is_some()
        {
            return Err(schema("duplicate boundary port index"));
        }
    }
    Ok((
        inputs.into_values().collect(),
        outputs.into_values().collect(),
    ))
}

fn connect_hadamard_paths(
    edges: &mut Vec<(usize, usize, EdgeKind)>,
    links: &[Vec<QuantomaticEndpoint>],
) -> Result<(), PyzxError> {
    use QuantomaticEndpoint::{Hadamard, Vertex};
    if links.iter().any(|neighbors| neighbors.len() != 2) {
        return Err(schema(
            "Hadamard edge placeholder must have exactly two legs",
        ));
    }
    let mut visited = vec![false; links.len()];
    for (index, neighbors) in links.iter().enumerate() {
        let start = neighbors.iter().find_map(|end| match end {
            Vertex(id) => Some(*id),
            Hadamard(_) => None,
        });
        if let Some(start) = start
            && !visited[index]
        {
            let mut previous = Vertex(start);
            let mut current = index;
            let mut odd = false;
            loop {
                visited[current] = true;
                odd = !odd;
                let neighbors = &links[current];
                let next = if neighbors[0] == previous {
                    neighbors[1]
                } else {
                    neighbors[0]
                };
                match next {
                    Vertex(end) => {
                        let kind = if odd {
                            EdgeKind::Hadamard
                        } else {
                            EdgeKind::Plain
                        };
                        edges.push((start, end, kind));
                        break;
                    }
                    Hadamard(next) => {
                        previous = Hadamard(current);
                        current = next;
                    }
                }
            }
        }
    }
    if !visited.into_iter().all(|seen| seen) {
        return Err(PyzxError::Unsupported(
            "closed chain of Quantomatic Hadamard placeholders",
        ));
    }
    Ok(())
}

fn decode_v2(doc: &Object<'_>) -> Result<GraphData, PyzxError> {
    check_fields(
        doc,
        &[
            "version",
            "backend",
            "variable_types",
            "name",
            "inputs",
            "outputs",
            "scalar",
            "edata",
            "auto_simplify",
            "vertices",
            "edges",
        ],
    )?;
    let backend = field(doc, "backend")?.string("backend")?;
    let (simple, simplifies) = match backend {
        "simple" => (true, true),
        "multigraph" => (
            false,
            match doc.get("auto_simplify") {
                None => true,
                Some(Json::Bool(value)) => *value,
                Some(Json::String(value)) if value == "true" || value == "false" => value == "true",
                _ => return Err(schema("auto_simplify must be a boolean")),
            },
        ),
        _ => return Err(PyzxError::Unsupported("version 2 graph backend")),
    };
    let inputs = optional_array(doc, "inputs")?;
    let outputs = optional_array(doc, "outputs")?;
    let mut graph = GraphData {
        inputs: inputs.len(),
        outputs: outputs.len(),
        ..GraphData::default()
    };
    let mut ports = BTreeMap::new();
    for (index, value) in inputs.iter().chain(outputs).enumerate() {
        if ports.insert(value.id("port vertex id")?, index).is_some() {
            return Err(schema("duplicate port vertex id"));
        }
    }
    let mut vertices = BTreeMap::new();
    for value in field(doc, "vertices")?.array("vertices")? {
        let vertex = value.object("vertex")?;
        check_fields(vertex, &["id", "t", "pos", "phase", "data", "is_ground"])?;
        check_position(field(vertex, "pos")?)?;
        if optional_bool(vertex, "is_ground")? {
            return Err(PyzxError::Unsupported("grounded vertex"));
        }
        let id = field(vertex, "id")?.id("vertex id")?;
        if vertices.contains_key(&id) {
            return Err(schema(format!("duplicate vertex id {id}")));
        }
        let phase = optional_turns(vertex, "phase")?;
        let vertex = match (
            field(vertex, "t")?.number("vertex type")?,
            ports.remove(&id),
        ) {
            ("0", Some(port)) if phase.is_zero() => port,
            ("0", _) | ("1" | "2", Some(_)) => {
                return Err(schema("port must be a phase-free boundary vertex"));
            }
            ("1", None) => graph.push_spider(SpiderColor::Z, phase),
            ("2", None) => graph.push_spider(SpiderColor::X, phase),
            _ => {
                return Err(PyzxError::Unsupported(
                    "vertex type other than boundary or Z/X spider",
                ));
            }
        };
        vertices.insert(id, vertex);
    }
    if !ports.is_empty() {
        return Err(schema("input or output references an unknown vertex"));
    }
    let mut seen = BTreeSet::new();
    for edge in field(doc, "edges")?.array("edges")? {
        let [a, b, ty] = edge.array("edge triple")? else {
            return Err(schema("expected a version 2 edge triple"));
        };
        let endpoint = |value: &Json<'_>| {
            let id = value.id("edge vertex id")?;
            vertices
                .get(&id)
                .copied()
                .ok_or_else(|| schema(format!("edge references unknown vertex {id}")))
        };
        let (a, b) = (endpoint(a)?, endpoint(b)?);
        let ty = ty.number("edge type")?;
        let kind = match ty {
            "1" => EdgeKind::Plain,
            "2" => EdgeKind::Hadamard,
            _ => {
                return Err(PyzxError::Unsupported(
                    "edge type other than plain or Hadamard",
                ));
            }
        };
        // PyZX v2 may mutate repeated edges during loading, then overwrite the scalar
        // that normalization produced. Such input is ambiguous, not a faithful graph.
        if simplifies
            && (a == b || !seen.insert((a.min(b), a.max(b), if simple { "" } else { ty })))
        {
            return Err(PyzxError::Unsupported(
                "loops or duplicate edges with an auto-simplifying version 2 backend",
            ));
        }
        graph.edges.push((a, b, kind));
    }
    Ok(graph)
}

fn exact_turns(phase: &Phase) -> Result<BigRational, PyzxError> {
    let expr = phase.to_expr();
    let pi = Expr::exact_constant(ExactConstant::Pi);
    if expr == pi {
        return Ok(BigRational::one());
    }
    if expr.is_zero() {
        return Ok(BigRational::zero());
    }
    if let ExprView::Mul([a, b]) = expr.view() {
        if a == &pi
            && let Some(coefficient) = b.as_rational()
        {
            return Ok(coefficient.clone());
        }
        if b == &pi
            && let Some(coefficient) = a.as_rational()
        {
            return Ok(coefficient.clone());
        }
    }
    Err(PyzxError::Unsupported(
        "phase other than an exact rational multiple of π",
    ))
}

fn phase_from_turns(turns: BigRational) -> Result<Phase, ZxError> {
    let angle = Expr::mul([
        Expr::from_normalized_rational(turns),
        Expr::exact_constant(ExactConstant::Pi),
    ]);
    Phase::check_input(&angle)?;
    Ok(Phase::from_expr(&angle))
}

fn optional_turns(object: &Object<'_>, key: &str) -> Result<BigRational, PyzxError> {
    object
        .get(key)
        .map_or_else(|| Ok(BigRational::zero()), read_turns)
}

fn read_turns(value: &Json<'_>) -> Result<BigRational, PyzxError> {
    let text = value.string("phase")?;
    let text = text.replace(' ', "").to_ascii_lowercase();
    if text.is_empty() {
        return Ok(BigRational::zero());
    }
    let unsupported = PyzxError::Unsupported("phase other than an exact rational multiple of π");
    let text = text.replace("\\pi", "π").replace("pi", "π");
    let mut rational = String::new();
    let text = if let Some((before, after)) = text.split_once('π') {
        if !(after.is_empty() || after.starts_with('/')) {
            return Err(unsupported);
        }
        rational.push_str(match before.strip_suffix('*').unwrap_or(before) {
            "" | "+" => "1",
            "-" => "-1",
            value => value,
        });
        rational.push_str(after);
        rational.as_str()
    } else {
        &text
    };
    let (numer, denom) = text.split_once('/').unwrap_or((text, "1"));
    let numer: BigInt = numer.parse().map_err(|_| unsupported.clone())?;
    let denom: BigInt = denom.parse().map_err(|_| unsupported)?;
    if denom.is_zero() {
        return Err(schema("phase denominator must be nonzero"));
    }
    Ok(BigRational::new(numer, denom))
}

fn schema(reason: impl Into<String>) -> PyzxError {
    PyzxError::Schema(reason.into())
}

fn field<'a, 'src>(object: &'a Object<'src>, key: &str) -> Result<&'a Json<'src>, PyzxError> {
    object
        .get(key)
        .ok_or_else(|| schema(format!("missing {key:?} field")))
}

fn check_fields(object: &Object<'_>, keys: &[&str]) -> Result<(), PyzxError> {
    if let Some(key) = object.keys().find(|key| !keys.contains(&key.as_str())) {
        return Err(schema(format!("unexpected field {key:?}")));
    }
    Ok(())
}

fn require_empty(object: &Object<'_>, key: &'static str) -> Result<(), PyzxError> {
    if let Some(value) = object.get(key)
        && !value.object(key)?.is_empty()
    {
        return Err(PyzxError::Unsupported(key));
    }
    Ok(())
}

fn optional_bool(object: &Object<'_>, key: &str) -> Result<bool, PyzxError> {
    match object.get(key) {
        None => Ok(false),
        Some(Json::Bool(value)) => Ok(*value),
        _ => Err(schema(format!("{key} must be a boolean"))),
    }
}

fn optional_array<'a, 'src>(
    object: &'a Object<'src>,
    key: &str,
) -> Result<&'a [Json<'src>], PyzxError> {
    object.get(key).map_or(Ok(&[]), |value| value.array(key))
}

fn check_position(value: &Json<'_>) -> Result<(), PyzxError> {
    let [Json::Number(_), Json::Number(_)] = value.array("position")? else {
        return Err(schema("expected a pair of numbers for vertex position"));
    };
    Ok(())
}

trait JsonExpect<'a> {
    fn object(&self, context: &str) -> Result<&BTreeMap<String, Json<'a>>, PyzxError>;
    fn array(&self, context: &str) -> Result<&[Self], PyzxError>
    where
        Self: Sized;
    fn string(&self, context: &str) -> Result<&str, PyzxError>;
    fn number(&self, context: &str) -> Result<&'a str, PyzxError>;
    fn id(&self, context: &str) -> Result<u64, PyzxError>;
}

impl<'a> JsonExpect<'a> for Json<'a> {
    fn object(&self, context: &str) -> Result<&BTreeMap<String, Json<'a>>, PyzxError> {
        if let Self::Object(object) = self {
            Ok(object)
        } else {
            Err(schema(format!("{context} must be an object")))
        }
    }

    fn array(&self, context: &str) -> Result<&[Self], PyzxError> {
        if let Self::Array(array) = self {
            Ok(array)
        } else {
            Err(schema(format!("{context} must be an array")))
        }
    }

    fn string(&self, context: &str) -> Result<&str, PyzxError> {
        if let Self::String(text) = self {
            Ok(text)
        } else {
            Err(schema(format!("{context} must be a string")))
        }
    }

    fn number(&self, context: &str) -> Result<&'a str, PyzxError> {
        if let Self::Number(number) = self {
            Ok(number)
        } else {
            Err(schema(format!("{context} must be a number")))
        }
    }

    fn id(&self, context: &str) -> Result<u64, PyzxError> {
        self.number(context)?
            .parse()
            .map_err(|_| schema(format!("{context} must be a nonnegative integer")))
    }
}

impl From<SyntaxError> for PyzxError {
    fn from((offset, reason): SyntaxError) -> Self {
        Self::Json { offset, reason }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qinfo::circuit::{Circuit, Gate};
    use symrs_core::DomainCondition;

    #[test]
    fn circuit_and_rewrite_scalars_survive_exact_roundtrips() {
        let mut circuit = Circuit::new(2).unwrap();
        for gate in [
            Gate::H(0),
            Gate::Cnot(0, 1),
            Gate::Cz(1, 0),
            Gate::Rz(0, Phase::pi(2, 7).to_expr()),
        ] {
            circuit.push(gate).unwrap();
        }
        circuit.add_global_phase(Phase::pi(1, 4).to_expr()).unwrap();
        let lowered = circuit.to_zx().unwrap();
        let before = lowered.to_pyzx_json();
        assert!(before.contains(r#""power2":2"#));
        assert_eq!(
            ZxDiagram::from_pyzx_json(&before)
                .unwrap()
                .to_matrix()
                .unwrap(),
            circuit.unitary().unwrap()
        );

        let mut cancel = Circuit::new(2).unwrap();
        for _ in 0..2 {
            cancel.push(Gate::Cnot(1, 0)).unwrap();
        }
        let mut rewritten = cancel.to_zx().unwrap();
        assert!(rewritten.to_pyzx_json().contains(r#""power2":2"#));
        assert!(rewritten.simplify().unwrap() > 0);
        let after = rewritten.to_pyzx_json();
        assert!(after.contains(r#""power2":0"#));
        assert_eq!(
            ZxDiagram::from_pyzx_json(&after)
                .unwrap()
                .to_matrix()
                .unwrap(),
            cancel.unitary().unwrap()
        );
    }

    #[test]
    fn quantomatic_fixture_uses_port_annotations_not_names_or_positions() {
        let fixture = r#"{
            "wire_vertices": {
                "a": {"annotation":{"boundary":true,"coord":[0,-30],"input":11}},
                "z": {"annotation":{"boundary":true,"coord":[0,-90],"input":5}},
                "a_out": {"annotation":{"boundary":true,"coord":[3,2],"output":1}},
                "z_out": {"annotation":{"boundary":true,"coord":[3,3],"output":0}}
            },
            "node_vertices": {
                "spider \ud83d\udd78": {"annotation":{"coord":[1,1e1]},"data":{"type":"Z","value":"\u03c0/7"}},
                "H": {"annotation":{"coord":[2,0]},"data":{"type":"hadamard","is_edge":"true"}}
            },
            "undir_edges": {
                "e1": {"src":"a","tgt":"spider 🕸"},
                "e2": {"src":"H","tgt":"spider 🕸"},
                "e3": {"src":"H","tgt":"z_out"},
                "e4": {"src":"z","tgt":"a_out"}
            },
            "scalar": "{\"power2\":0,\"phase\":\"1/4\"}"
        }"#;
        let mut expected = Circuit::new(2).unwrap();
        for gate in [
            Gate::Phase(1, Phase::pi(1, 7).to_expr()),
            Gate::H(1),
            Gate::Cnot(0, 1),
            Gate::Cnot(1, 0),
            Gate::Cnot(0, 1),
        ] {
            expected.push(gate).unwrap();
        }
        expected
            .add_global_phase(Phase::pi(1, 4).to_expr())
            .unwrap();
        let imported = ZxDiagram::from_pyzx_json(fixture).unwrap();
        assert_eq!(imported.to_matrix().unwrap(), expected.unitary().unwrap());
    }

    #[test]
    fn v2_multigraph_preserves_parallel_edges_and_hadamard_loops() {
        let fixture = r#"{
            "version":2,"backend":"multigraph","auto_simplify":false,
            "inputs":[91],"outputs":[7],
            "vertices":[{"id":7,"t":0,"pos":[4,0]}, {"id":91,"t":0,"pos":[0,0]},
                {"id":56,"t":1,"pos":[1,0]}, {"id":13,"t":1,"pos":[2,0]}],
            "edges":[[91,56,1],[56,13,1],[56,13,1],[56,56,2],[13,7,1]],
            "scalar":{"power2":1,"phase":"0"}
        }"#;
        let parsed = ZxDiagram::from_pyzx_json(fixture).unwrap();
        let mut expected = Circuit::new(1).unwrap();
        expected.push(Gate::Z(0)).unwrap();
        assert_eq!(parsed.to_matrix().unwrap(), expected.unitary().unwrap());
        let serialized = parsed.to_pyzx_json();
        assert_eq!(serialized.matches(r#""is_edge":"true""#).count(), 3);
        let roundtrip = ZxDiagram::from_pyzx_json(&serialized).unwrap();
        assert_eq!(roundtrip.edges.len(), 5);
        assert_eq!(roundtrip.to_matrix().unwrap(), expected.unitary().unwrap());
        assert!(ZxDiagram::from_pyzx_json(&fixture.replace("false", "true")).is_err());
    }

    #[test]
    fn legacy_caps_and_cups_roundtrip() {
        for input in [true, false] {
            for kind in [EdgeKind::Plain, EdgeKind::Hadamard] {
                let mut diagram =
                    ZxDiagram::new(if input { 2 } else { 0 }, if input { 0 } else { 2 }).unwrap();
                let endpoints = if input {
                    [diagram.input(0).unwrap(), diagram.input(1).unwrap()]
                } else {
                    [diagram.output(0).unwrap(), diagram.output(1).unwrap()]
                };
                diagram.connect(endpoints[0], endpoints[1], kind).unwrap();
                let raw = diagram.to_pyzx_json();
                assert_eq!(
                    raw.matches(r#""is_edge":"true""#).count(),
                    2 * usize::from(input) + usize::from(kind == EdgeKind::Hadamard)
                );
                assert_eq!(
                    raw.matches(r#""coord":[-2,"#).count(),
                    2 * usize::from(input)
                );
                let parsed = ZxDiagram::from_pyzx_json(&raw).unwrap();
                assert_eq!(parsed.to_matrix().unwrap(), diagram.to_matrix().unwrap());
            }
        }
    }

    #[test]
    fn scalar_phase_nodes_and_zero_have_exact_tensor_semantics() {
        let source =
            r#"{"wire_vertices":{},"scalar":{"power2":-1,"phase":"-1/4","phasenodes":["1/2"]}}"#;
        let diagram = ZxDiagram::from_pyzx_json(source).unwrap();
        assert_eq!(
            diagram.to_matrix().unwrap(),
            ZxDiagram::new(0, 0).unwrap().to_matrix().unwrap()
        );
        let source = source.replace(r#""phasenodes""#, r#""is_zero":true,"phasenodes""#);
        let zero = ZxDiagram::from_pyzx_json(&source).unwrap();
        assert_eq!(
            zero.to_matrix().unwrap(),
            symrs::SymbolicExprMatrix::from_triplets(1, 1, []).unwrap()
        );
    }

    #[test]
    fn refuses_unsupported_and_malformed_input_instead_of_dropping_data() {
        let minimal = r#"{"node_vertices":{"v":{"annotation":{"coord":[0,0]},"data":{"type":"Z","value":"2/3"}}}}"#;
        assert!(ZxDiagram::from_pyzx_json(minimal).is_ok());
        for phase in ["1/0", "x", "0.5", "1\\pi2"] {
            assert!(
                ZxDiagram::from_pyzx_json(&minimal.replace("2/3", phase)).is_err(),
                "{phase}"
            );
        }
        assert!(
            ZxDiagram::from_pyzx_json(
                &minimal.replace(r#""type":"Z""#, r#""type":"Z","ground":true"#)
            )
            .is_err()
        );
        assert!(
            ZxDiagram::from_pyzx_json(&minimal.replace(r#""type":"Z""#, r#""type":"Z_box""#))
                .is_err()
        );
        for value in [
            r#""floatfactor":"0.5""#,
            r#""sum_of_phases":{"1/3":2}"#,
            r#""is_unknown":[true]"#,
        ] {
            let malformed =
                format!(r#"{{"node_vertices":{{}},"scalar":{{"power2":0,"phase":"0",{value}}}}}"#);
            assert!(matches!(
                ZxDiagram::from_pyzx_json(&malformed),
                Err(PyzxError::Unsupported(_))
            ));
        }
        for json in [
            r#"{"wire_vertices":{},}"#,
            r#"{"wire_vertices":{},"wire_vertices":{}}"#,
            r#"{"wire_vertices":{}}x"#,
            r#"{"wire_vertices":{},"annotation":{"num":01}}"#,
            r#"{"wire_vertices":{},"annotation":{"bad":"\ud800"}}"#,
        ] {
            assert!(
                matches!(ZxDiagram::from_pyzx_json(json), Err(PyzxError::Json { .. })),
                "{json}"
            );
        }
        assert!(matches!(
            ZxDiagram::from_pyzx_json(&"[".repeat(65)),
            Err(PyzxError::Json {
                reason: "nesting limit exceeded",
                ..
            })
        ));
    }

    #[test]
    fn rejects_non_pyzx_export_conditions() {
        let mut symbolic = ZxDiagram::new(0, 0).unwrap();
        symbolic
            .add_spider(SpiderColor::Z, Expr::symbol("angle"))
            .unwrap();
        assert!(matches!(
            symbolic.try_to_pyzx_json(),
            Err(PyzxError::Unsupported(_))
        ));
        let mut conditional = ZxDiagram::new(0, 0).unwrap();
        let angle = Phase::pi(1, 3)
            .to_expr()
            .with_conditions([DomainCondition::NonZero(Expr::symbol("x"))]);
        conditional.add_spider(SpiderColor::X, angle).unwrap();
        assert!(matches!(
            conditional.try_to_pyzx_json(),
            Err(PyzxError::Unsupported("diagram domain conditions"))
        ));
        let dangling = ZxDiagram::new(1, 0).unwrap();
        assert!(matches!(
            dangling.try_to_pyzx_json(),
            Err(PyzxError::Diagram(ZxError::BoundaryDegree(_)))
        ));
    }
}
