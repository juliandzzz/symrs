//! Exact scalar SPICE deck import and export for linear MNA.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use symrs::{ExprIoLimits, ParseOptions, parse_expr_with};
use symrs_core::{Expr, Symbol};
use thiserror::Error;

use crate::{CircuitError, Component, MAX_COMPONENTS, Netlist, Node, Port};

/// An imported SPICE deck and the exact linear circuit it describes.
#[derive(Clone, Debug)]
pub struct SpiceNetlist {
    netlist: Netlist,
    title: String,
    params: BTreeMap<String, Expr>,
    nodes: NodeNames,
    sources: BTreeMap<String, Symbol>,
    body: String,
}

/// Invalid or unsupported SPICE input or a circuit that cannot be exported faithfully.
#[derive(Debug, Error)]
pub enum SpiceError {
    #[error("SPICE input exceeds {MAX_DECK_BYTES} bytes")]
    InputLimit,
    #[error("SPICE line {line}: {message}")]
    Syntax { line: usize, message: String },
    #[error("cyclic SPICE parameter reference involving {0}")]
    ParameterCycle(String),
    #[error(transparent)]
    Circuit(#[from] CircuitError),
    #[error("cannot export SPICE: {0}")]
    Unrepresentable(String),
}

impl Netlist {
    /// Imports R, C, L, V, I, E, G, F, H, `.PARAM`, and an optional final `.END`.
    ///
    /// Use `* title` on the first line for a free-form title. A leading blank
    /// line marks a titleless deck. Without either marker, short descriptive
    /// titles and titles that cannot be device or directive names are accepted;
    /// ambiguous first lines are rejected. Node, branch, and parameter names are
    /// ASCII-case-insensitive. `0` and `gnd` both denote ground. F/H sense an
    /// independent voltage source.
    ///
    /// Independent V/I sources accept a bare scalar, `DC <scalar>`, or
    /// `AC <amplitude> [<phase>]`. The phase must be an integer multiple of 90
    /// degrees, giving an exact Gaussian-rational phasor as the nominal MNA drive.
    /// A transfer function still uses a unit-amplitude drive. Mixed DC/AC clauses
    /// and waveform sources such as PULSE and SIN are unsupported.
    ///
    /// Scalar values are exact signed decimal/scientific literals with optional
    /// T/G/MEG/k/m/u/n/p/f suffix, `{numerator/denominator}`, or a bare or braced
    /// parameter name. Capacitors and inductors accept an optional `IC=<scalar>`
    /// initial condition. Parameter aliases are resolved transitively; undeclared
    /// names remain symbolic and `s` is reserved for the Laplace variable.
    ///
    /// # Errors
    /// Rejects syntax outside this subset, cyclic parameters and invalid MNA
    /// declarations. Does not run the solver or check circuit solvability.
    pub fn from_spice(netlist: &str) -> Result<SpiceNetlist, SpiceError> {
        parse_deck(netlist)
    }

    /// Exports a representable circuit as a SPICE deck with numeric node labels.
    ///
    /// See [`Self::try_to_spice`] for the supported subset. To retain imported
    /// node names and parameter declarations, use [`SpiceNetlist::to_spice`].
    ///
    /// # Panics
    /// Panics if the circuit cannot be expressed in the supported SPICE subset.
    pub fn to_spice(&self, title: &str) -> String {
        self.try_to_spice(title)
            .expect("SPICE-representable circuit")
    }
}

impl SpiceNetlist {
    /// Returns the original title, or an empty string for a titleless deck.
    pub fn title(&self) -> &str {
        &self.title
    }

    /// Returns declared values (not recursively resolved), keyed by lowercase name.
    pub fn params(&self) -> &BTreeMap<String, Expr> {
        &self.params
    }

    /// Looks up a node name without regard to ASCII case.
    pub fn node(&self, name: &str) -> Option<Node> {
        if is_ground(name) {
            return Some(Node::GROUND);
        }
        self.nodes.by_name.get(&name.to_ascii_lowercase()).copied()
    }

    /// Returns a node’s first spelling in the deck, or `0` for ground.
    pub fn node_name(&self, node: Node) -> Option<&str> {
        self.nodes
            .original
            .get(node.label() as usize)
            .map(String::as_str)
    }

    /// Returns an independent source’s MNA symbol using a case-insensitive lookup.
    pub fn source(&self, name: &str) -> Option<&Symbol> {
        self.sources.get(&name.to_ascii_lowercase())
    }

    /// Returns the Laplace variable used by the imported circuit (`s`).
    pub fn laplace(&self) -> &Symbol {
        self.netlist.laplace()
    }

    /// Borrows the exact MNA circuit, with known parameter values substituted.
    pub fn netlist(&self) -> &Netlist {
        &self.netlist
    }

    /// Takes ownership of the exact MNA circuit, discarding SPICE metadata.
    pub fn into_netlist(self) -> Netlist {
        self.netlist
    }

    /// Exports the validated declarations with a replacement title.
    ///
    /// Preserves names, numeric literals, parameter declarations and statement
    /// order, but removes comments, folds continuations and appends `.END`.
    pub fn to_spice(&self, title: &str) -> String {
        deck_text(title, &self.body)
    }
}

const MAX_DECK_BYTES: usize = 1_048_576;
const LAPLACE: &str = "s";

#[derive(Clone, Debug)]
struct NodeNames {
    by_name: BTreeMap<String, Node>,
    original: Vec<String>,
}

struct Statement {
    line: usize,
    text: String,
}

fn parse_deck(input: &str) -> Result<SpiceNetlist, SpiceError> {
    let (title, statements) = logical_statements(input)?;
    let mut nodes = NodeNames {
        by_name: BTreeMap::new(),
        original: vec!["0".into()],
    };
    let mut names = BTreeMap::new();
    let mut sources = BTreeMap::new();
    let mut symbols = BTreeMap::new();
    let mut params = BTreeMap::new();
    let mut branches = Vec::new();
    let mut body = String::new();
    for statement in &statements {
        let line = statement.line;
        let tokens = statement.tokens()?;
        let [head, tail @ ..] = tokens.as_slice() else {
            unreachable!("nonempty logical statement")
        };
        if head.eq_ignore_ascii_case(".end") {
            if !tail.is_empty() || line != statements.last().expect("iterating statements").line {
                return Err(syntax(
                    line,
                    ".END must be the final statement without arguments",
                ));
            }
            break;
        }
        if head.eq_ignore_ascii_case(".param") {
            parse_params(tail, line, &mut symbols, &mut params)?;
        } else if head.starts_with('.') {
            return Err(syntax(line, format!("unsupported directive {head}")));
        } else {
            if branches.len() == MAX_COMPONENTS {
                return Err(CircuitError::ComponentLimit.into());
            }
            if !name_token(head) {
                return Err(syntax(line, format!("invalid branch name {head}")));
            }
            let name = Symbol::new(head);
            let folded = head.to_ascii_lowercase();
            let kind = head.as_bytes()[0].to_ascii_uppercase();
            if names.insert(folded.clone(), (name.clone(), kind)).is_some() {
                return Err(syntax(line, format!("duplicate branch {head}")));
            }
            let component = parse_branch(kind, tail, line, &mut nodes, &mut symbols)?;
            if matches!(kind, b'V' | b'I') {
                sources.insert(folded, name.clone());
            }
            branches.push((line, name, component));
        }
        writeln!(body, "{}", statement.text.replace('\r', " ")).expect("writing to String");
    }
    let resolved = resolve_params(&params)?;
    let declarations = branches
        .into_iter()
        .map(|(line, name, mut component)| {
            bind_component(&mut component, line, &resolved, &names)?;
            Ok((name, component))
        })
        .collect::<Result<Vec<_>, SpiceError>>()?;
    let netlist = Netlist::new(&Symbol::new(LAPLACE), declarations)?;
    Ok(SpiceNetlist {
        netlist,
        title,
        params,
        nodes,
        sources,
        body,
    })
}

fn logical_statements(input: &str) -> Result<(String, Vec<Statement>), SpiceError> {
    if input.len() > MAX_DECK_BYTES {
        return Err(SpiceError::InputLimit);
    }
    let input = input.trim_start_matches('\u{feff}');
    let titleless = input
        .lines()
        .next()
        .is_some_and(|line| line.trim().is_empty());
    let mut lines = input
        .lines()
        .enumerate()
        .map(|(index, text)| (index + 1, text.trim()))
        .filter(|(_, text)| !text.is_empty() && !text.starts_with(';'))
        .peekable();
    let mut title = String::new();
    if let Some(&(line, text)) = lines.peek() {
        if let Some(comment) = text.strip_prefix('*') {
            title = comment.trim().into();
            lines.next();
        } else if !titleless {
            let text = text
                .split(';')
                .next()
                .expect("split yields first field")
                .trim_end();
            if bare_title(text, line)? {
                title = text.into();
                lines.next();
            }
        }
    }
    let mut statements: Vec<Statement> = Vec::new();
    for (line, text) in lines {
        if text.starts_with('*') {
            continue;
        }
        let text = text
            .split(';')
            .next()
            .expect("split yields first field")
            .trim_end();
        if let Some(continuation) = text.strip_prefix('+') {
            let Some(previous) = statements.last_mut() else {
                return Err(syntax(line, "continuation has no preceding statement"));
            };
            if continuation.trim().is_empty() {
                return Err(syntax(line, "empty continuation"));
            }
            previous.text.push(' ');
            previous.text.push_str(continuation.trim_start());
        } else if !text.is_empty() {
            statements.push(Statement {
                line,
                text: text.into(),
            });
        }
    }
    Ok((title, statements))
}

fn bare_title(text: &str, line: usize) -> Result<bool, SpiceError> {
    let mut words = text.split_ascii_whitespace();
    let head = words.next().expect("nonempty first line");
    if head.starts_with(['.', '+']) {
        return Ok(false);
    }
    if !head.as_bytes()[0].is_ascii_alphabetic() || !name_token(head) {
        return Ok(true);
    }
    if !head.bytes().all(|byte| byte.is_ascii_alphabetic()) {
        return Ok(false);
    }
    let words: Vec<_> = words.collect();
    if words.iter().any(|word| {
        is_ground(word)
            || word.starts_with(['{', '+', '-'])
            || !word.bytes().any(|byte| byte.is_ascii_alphabetic())
            || word.as_bytes()[0].is_ascii_digit()
    }) {
        return Ok(false);
    }
    match words.len() {
        0..=2 if head.len() > 1 => Ok(true),
        0..=2 => Ok(false),
        _ => Err(syntax(
            line,
            "ambiguous first line; prefix a title with * or leave the first line blank for a deck without a title",
        )),
    }
}

impl Statement {
    fn tokens(&self) -> Result<Vec<&str>, SpiceError> {
        let mut tokens = Vec::new();
        let mut rest = self.text.as_str();
        while !rest.is_empty() {
            let end = if rest.starts_with('{') {
                rest.find('}')
                    .map(|end| end + 1)
                    .ok_or_else(|| syntax(self.line, "missing closing brace"))?
            } else if rest.starts_with('=') {
                1
            } else {
                rest.find(|ch: char| ch.is_ascii_whitespace() || ch == '=')
                    .unwrap_or(rest.len())
            };
            if rest.starts_with('{')
                && rest[end..]
                    .chars()
                    .next()
                    .is_some_and(|ch| !ch.is_ascii_whitespace())
            {
                return Err(syntax(self.line, "expected whitespace after braced value"));
            }
            tokens.push(&rest[..end]);
            rest = rest[end..].trim_start();
        }
        Ok(tokens)
    }
}

fn parse_params(
    tokens: &[&str],
    line: usize,
    symbols: &mut BTreeMap<String, Expr>,
    params: &mut BTreeMap<String, Expr>,
) -> Result<(), SpiceError> {
    let (assignments, rest) = tokens.as_chunks::<3>();
    if assignments.is_empty() || !rest.is_empty() {
        return Err(syntax(line, "expected .PARAM name=value assignments"));
    }
    for assignment in assignments {
        let [name, "=", value] = assignment else {
            return Err(syntax(line, "expected .PARAM name=value assignments"));
        };
        if !scalar_name(name) {
            return Err(syntax(
                line,
                format!("invalid or reserved parameter name {name}"),
            ));
        }
        let value = scalar(value, line, symbols)?;
        if params.insert(name.to_ascii_lowercase(), value).is_some() {
            return Err(syntax(line, format!("duplicate parameter {name}")));
        }
    }
    Ok(())
}

fn parse_branch(
    kind: u8,
    tokens: &[&str],
    line: usize,
    nodes: &mut NodeNames,
    symbols: &mut BTreeMap<String, Expr>,
) -> Result<Component, SpiceError> {
    use Component::*;
    let [positive, negative, fields @ ..] = tokens else {
        return Err(syntax(line, "expected two output terminals"));
    };
    let output = nodes.port(positive, negative, line)?;
    Ok(match kind {
        b'V' | b'I' => {
            let value = source_value(fields, line, symbols)?;
            if kind == b'V' {
                VoltageSource(output, value)
            } else {
                CurrentSource(output, value)
            }
        }
        b'R' => {
            let [value] = fields else {
                return Err(syntax(line, "expected a resistance scalar"));
            };
            Resistor(output, scalar(value, line, symbols)?)
        }
        b'C' => {
            let (value, initial) = reactive_fields(fields, line)?;
            Capacitor {
                port: output,
                capacitance: scalar(value, line, symbols)?,
                initial_voltage: initial_scalar(initial, line, symbols)?,
            }
        }
        b'L' => {
            let (value, initial) = reactive_fields(fields, line)?;
            Inductor {
                port: output,
                inductance: scalar(value, line, symbols)?,
                initial_current: initial_scalar(initial, line, symbols)?,
            }
        }
        b'E' | b'G' => {
            let [positive_control, negative_control, value] = fields else {
                return Err(syntax(
                    line,
                    "expected two control terminals and a gain scalar",
                ));
            };
            let control = nodes.port(positive_control, negative_control, line)?;
            let gain = scalar(value, line, symbols)?;
            if kind == b'E' {
                Vcvs {
                    output,
                    control,
                    gain,
                }
            } else {
                Vccs {
                    output,
                    control,
                    gain,
                }
            }
        }
        b'F' | b'H' => {
            let [control, value] = fields else {
                return Err(syntax(
                    line,
                    "expected a controlling voltage source and a gain scalar",
                ));
            };
            let control = Symbol::new(control);
            let gain = scalar(value, line, symbols)?;
            if kind == b'F' {
                Cccs {
                    output,
                    control,
                    gain,
                }
            } else {
                Ccvs {
                    output,
                    control,
                    gain,
                }
            }
        }
        _ => {
            return Err(syntax(
                line,
                format!("unsupported component type {}", char::from(kind)),
            ));
        }
    })
}

fn reactive_fields<'a>(
    fields: &[&'a str],
    line: usize,
) -> Result<(&'a str, Option<&'a str>), SpiceError> {
    match fields {
        [value] => Ok((*value, None)),
        [value, field, "=", initial] if field.eq_ignore_ascii_case("IC") => {
            Ok((*value, Some(*initial)))
        }
        _ => Err(syntax(
            line,
            "expected a value with an optional IC=<initial condition> field",
        )),
    }
}

fn initial_scalar(
    token: Option<&str>,
    line: usize,
    symbols: &mut BTreeMap<String, Expr>,
) -> Result<Expr, SpiceError> {
    match token {
        Some(token) => scalar(token, line, symbols),
        None => Ok(Expr::integer(0)),
    }
}

fn source_value(
    fields: &[&str],
    line: usize,
    symbols: &mut BTreeMap<String, Expr>,
) -> Result<Expr, SpiceError> {
    let value = match fields {
        [value] => *value,
        [mode, value] if mode.eq_ignore_ascii_case("DC") => *value,
        [mode, value] if mode.eq_ignore_ascii_case("AC") => *value,
        [mode, amplitude, phase] if mode.eq_ignore_ascii_case("AC") => {
            let amplitude = scalar(amplitude, line, symbols)?;
            let phase = parse_phase(phase, line)?;
            return Ok(phasor(amplitude, phase));
        }
        _ => {
            return Err(syntax(
                line,
                "expected a bare source scalar, a DC scalar, or an AC amplitude with an optional quadrantal phase",
            ));
        }
    };
    if value.eq_ignore_ascii_case("PULSE")
        || value.eq_ignore_ascii_case("SIN")
        || value.eq_ignore_ascii_case("DC")
        || value.eq_ignore_ascii_case("AC")
    {
        return Err(syntax(
            line,
            "expected a source scalar, not a clause or waveform keyword",
        ));
    }
    scalar(value, line, symbols)
}

fn parse_phase(token: &str, line: usize) -> Result<i32, SpiceError> {
    let degrees: i32 = token
        .parse()
        .map_err(|_| syntax(line, "expected an integer AC phase in degrees"))?;
    let normalized = degrees.rem_euclid(360);
    if matches!(normalized, 0 | 90 | 180 | 270) {
        Ok(normalized)
    } else {
        Err(syntax(
            line,
            "AC phase must be a multiple of 90 degrees; only exact Gaussian-rational phasors are supported",
        ))
    }
}

fn phasor(amplitude: Expr, phase: i32) -> Expr {
    match phase {
        0 => amplitude,
        90 => Expr::mul([amplitude, crate::imaginary_unit()]),
        180 => Expr::mul([Expr::integer(-1), amplitude]),
        270 => Expr::mul([Expr::integer(-1), amplitude, crate::imaginary_unit()]),
        _ => unreachable!("validated quadrantal phase"),
    }
}

impl NodeNames {
    fn port(&mut self, positive: &str, negative: &str, line: usize) -> Result<Port, SpiceError> {
        Ok(Port::new(
            self.bind(positive, line)?,
            self.bind(negative, line)?,
        ))
    }

    fn bind(&mut self, name: &str, line: usize) -> Result<Node, SpiceError> {
        if is_ground(name) {
            return Ok(Node::GROUND);
        }
        if !name_token(name) {
            return Err(syntax(line, format!("invalid node name {name}")));
        }
        Ok(*self
            .by_name
            .entry(name.to_ascii_lowercase())
            .or_insert_with(|| {
                let node = Node::new(
                    u32::try_from(self.original.len()).expect("bounded by component limit"),
                );
                self.original.push(name.into());
                node
            }))
    }
}

fn scalar(
    token: &str,
    line: usize,
    symbols: &mut BTreeMap<String, Expr>,
) -> Result<Expr, SpiceError> {
    let braced = token
        .strip_prefix('{')
        .and_then(|inner| inner.strip_suffix('}'));
    let value = braced.map_or(token, str::trim);
    if scalar_name(value) {
        return Ok(symbols
            .entry(value.to_ascii_lowercase())
            .or_insert_with(|| Expr::symbol(value))
            .clone());
    }
    let number =
        if let Some((numerator, denominator)) = braced.and_then(|inner| inner.split_once('/')) {
            parse_decimal(numerator.trim()).and_then(|numerator| {
                let denominator = parse_decimal(denominator.trim())?;
                let inverse = Expr::pow(denominator, -1).ok()?;
                Some(Expr::mul([numerator, inverse]))
            })
        } else {
            parse_decimal(value)
        };
    number.ok_or_else(|| syntax(line, format!("unsupported or out-of-range scalar {token}")))
}

fn parse_decimal(token: &str) -> Option<Expr> {
    let number = token.trim_end_matches(|ch: char| ch.is_ascii_alphabetic());
    let scale = match token[number.len()..].to_ascii_lowercase().as_str() {
        "" => 0,
        "t" => 12,
        "g" => 9,
        "meg" => 6,
        "k" => 3,
        "m" => -3,
        "u" => -6,
        "n" => -9,
        "p" => -12,
        "f" => -15,
        _ => return None,
    };
    let unsigned = number.trim_start_matches(['+', '-']);
    let mantissa =
        unsigned
            .split_once(['e', 'E'])
            .map_or(Some(unsigned), |(mantissa, exponent)| {
                let exponent = exponent.strip_prefix(['+', '-']).unwrap_or(exponent);
                (!exponent.is_empty() && exponent.bytes().all(|byte| byte.is_ascii_digit()))
                    .then_some(mantissa)
            })?;
    if number.len() - unsigned.len() > 1
        || !mantissa.bytes().any(|byte| byte.is_ascii_digit())
        || !mantissa
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'.')
        || mantissa.bytes().filter(|byte| *byte == b'.').count() > 1
    {
        return None;
    }
    let value = parse_expr_with(number, ParseOptions::mathematica()).ok()?;
    if scale == 0 {
        Some(value)
    } else {
        let factor = Expr::pow(Expr::integer(10), scale).expect("nonzero constant base");
        Some(Expr::mul([value, factor]))
    }
}

fn resolve_params(params: &BTreeMap<String, Expr>) -> Result<BTreeMap<String, Expr>, SpiceError> {
    let mut resolved = BTreeMap::new();
    for root in params.keys() {
        let mut chain = BTreeSet::new();
        let mut key = root.clone();
        let terminal = loop {
            if let Some(value) = resolved.get(&key) {
                break value;
            }
            if !chain.insert(key.clone()) {
                return Err(SpiceError::ParameterCycle(key));
            }
            let value = &params[&key];
            if let Some(alias) = value.as_symbol() {
                let alias = alias.name().to_ascii_lowercase();
                if params.contains_key(&alias) {
                    key = alias;
                    continue;
                }
            }
            break value;
        }
        .clone();
        resolved.extend(chain.into_iter().map(|name| (name, terminal.clone())));
    }
    Ok(resolved)
}

fn bind_component(
    component: &mut Component,
    line: usize,
    params: &BTreeMap<String, Expr>,
    names: &BTreeMap<String, (Symbol, u8)>,
) -> Result<(), SpiceError> {
    use Component::*;
    match component {
        Resistor(_, value)
        | VoltageSource(_, value)
        | CurrentSource(_, value)
        | Vccs { gain: value, .. }
        | Vcvs { gain: value, .. } => bind_value(value, params),
        Capacitor {
            capacitance,
            initial_voltage,
            ..
        } => {
            bind_value(capacitance, params);
            bind_value(initial_voltage, params);
        }
        Inductor {
            inductance,
            initial_current,
            ..
        } => {
            bind_value(inductance, params);
            bind_value(initial_current, params);
        }
        Cccs { control, gain, .. } | Ccvs { control, gain, .. } => {
            let Some((name, b'V')) = names.get(&control.name().to_ascii_lowercase()) else {
                return Err(syntax(
                    line,
                    format!(
                        "current control {} must name an independent voltage source",
                        control.name()
                    ),
                ));
            };
            *control = name.clone();
            bind_value(gain, params);
        }
        IdealOpAmp { .. } => unreachable!("SPICE parser never constructs an ideal op-amp"),
    }
    Ok(())
}

fn bind_value(value: &mut Expr, params: &BTreeMap<String, Expr>) {
    if let Some(resolved) = value
        .as_symbol()
        .and_then(|symbol| params.get(&symbol.name().to_ascii_lowercase()))
    {
        *value = resolved.clone();
    }
}

pub(super) fn export_netlist<'a>(
    branches: impl Iterator<Item = (&'a Symbol, &'a Component)> + Clone,
    laplace: &Symbol,
    title: &str,
) -> Result<String, SpiceError> {
    let declared = branches.clone().count();
    let mut generated = 0usize;
    let mut used_names = BTreeSet::new();
    let mut names = BTreeMap::new();
    let mut renamed = Vec::new();
    for (name, declaration) in branches.clone() {
        if matches!(declaration, Component::IdealOpAmp { .. }) {
            generated += 1;
            continue;
        }
        let kind = component_letter(declaration).expect("only ideal op-amps lack a device letter");
        let original = name.name();
        if name_token(original)
            && original.starts_with([kind, kind.to_ascii_lowercase()])
            && used_names.insert(original.to_ascii_lowercase())
        {
            names.insert(name, (original.to_owned(), kind));
        } else {
            renamed.push((name, kind));
        }
    }
    if declared + generated > MAX_COMPONENTS {
        return Err(SpiceError::Circuit(CircuitError::ComponentLimit));
    }
    for (name, kind) in renamed {
        let output = (1..)
            .map(|index| format!("{kind}{index}"))
            .find(|candidate| used_names.insert(candidate.to_ascii_lowercase()))
            .expect("finitely many branch names");
        names.insert(name, (output, kind));
    }
    let mut next_node = 1u32;
    if generated > 0 {
        for (_, declaration) in branches.clone() {
            for port in component_ports(declaration) {
                for node in [port.positive, port.negative] {
                    next_node = next_node.max(node.label().checked_add(1).ok_or_else(|| {
                        SpiceError::Unrepresentable(format!(
                            "node label {} leaves no internal node for an ideal op-amp",
                            node.label()
                        ))
                    })?);
                }
            }
        }
    }
    let mut body = String::new();
    let mut scalar_names = BTreeMap::new();
    let mut generated_index = 1usize;
    for (name, declaration) in branches {
        use Component::*;
        if let IdealOpAmp { output, input } = declaration {
            let node = next_node;
            next_node = next_node.checked_add(1).ok_or_else(|| {
                SpiceError::Unrepresentable(
                    "no internal node label remains for an ideal op-amp".into(),
                )
            })?;
            let constraint = next_generated_name('E', &mut generated_index, &mut used_names);
            let bootstrap = next_generated_name('E', &mut generated_index, &mut used_names);
            writeln!(
                body,
                "{constraint} {} {} {} {} 1",
                output.positive.label(),
                node,
                input.positive.label(),
                input.negative.label()
            )
            .expect("writing to String");
            writeln!(
                body,
                "{bootstrap} {} {} {} {} 1",
                node,
                output.negative.label(),
                output.positive.label(),
                output.negative.label()
            )
            .expect("writing to String");
            continue;
        }
        let port = declaration.output();
        write!(
            body,
            "{} {} {} ",
            names[name].0,
            port.positive.label(),
            port.negative.label()
        )
        .expect("writing to String");
        match declaration {
            Resistor(_, value) => {
                let value = export_value(name, value, laplace, &mut scalar_names)?;
                writeln!(body, "{value}").expect("writing to String");
            }
            Capacitor {
                capacitance,
                initial_voltage,
                ..
            } => {
                let value = export_value(name, capacitance, laplace, &mut scalar_names)?;
                if initial_voltage.is_zero() {
                    writeln!(body, "{value}").expect("writing to String");
                } else {
                    let initial = export_value(name, initial_voltage, laplace, &mut scalar_names)?;
                    writeln!(body, "{value} IC={initial}").expect("writing to String");
                }
            }
            Inductor {
                inductance,
                initial_current,
                ..
            } => {
                let value = export_value(name, inductance, laplace, &mut scalar_names)?;
                if initial_current.is_zero() {
                    writeln!(body, "{value}").expect("writing to String");
                } else {
                    let initial = export_value(name, initial_current, laplace, &mut scalar_names)?;
                    writeln!(body, "{value} IC={initial}").expect("writing to String");
                }
            }
            VoltageSource(_, value) | CurrentSource(_, value) => {
                let value = export_source(name, value, laplace, &mut scalar_names)?;
                writeln!(body, "{value}").expect("writing to String");
            }
            Vccs { control, gain, .. } | Vcvs { control, gain, .. } => {
                write!(
                    body,
                    "{} {} ",
                    control.positive.label(),
                    control.negative.label()
                )
                .expect("writing to String");
                let gain = export_value(name, gain, laplace, &mut scalar_names)?;
                writeln!(body, "{gain}").expect("writing to String");
            }
            Cccs { control, gain, .. } | Ccvs { control, gain, .. } => {
                let Some((control_name, kind)) = names.get(control) else {
                    return Err(SpiceError::Unrepresentable(format!(
                        "{} must sense an independent voltage source",
                        name.name()
                    )));
                };
                if *kind != 'V' {
                    return Err(SpiceError::Unrepresentable(format!(
                        "{} must sense an independent voltage source",
                        name.name()
                    )));
                }
                write!(body, "{control_name} ").expect("writing to String");
                let gain = export_value(name, gain, laplace, &mut scalar_names)?;
                writeln!(body, "{gain}").expect("writing to String");
            }
            IdealOpAmp { .. } => unreachable!("ideal op-amps were expanded before writing"),
        }
    }
    let deck = deck_text(title, &body);
    if deck.len() > MAX_DECK_BYTES {
        return Err(SpiceError::Unrepresentable(format!(
            "deck exceeds {MAX_DECK_BYTES} bytes"
        )));
    }
    Ok(deck)
}

fn component_ports(component: &Component) -> Vec<Port> {
    use Component::*;
    match component {
        Resistor(port, _) | VoltageSource(port, _) | CurrentSource(port, _) => vec![*port],
        Capacitor { port, .. } | Inductor { port, .. } => vec![*port],
        Vccs {
            output, control, ..
        }
        | Vcvs {
            output, control, ..
        } => {
            vec![*output, *control]
        }
        Cccs { output, .. } | Ccvs { output, .. } => vec![*output],
        IdealOpAmp { output, input } => vec![*output, *input],
    }
}

fn next_generated_name(prefix: char, index: &mut usize, used: &mut BTreeSet<String>) -> String {
    loop {
        let candidate = format!("{prefix}{index}");
        *index += 1;
        if used.insert(candidate.to_ascii_lowercase()) {
            return candidate;
        }
    }
}

fn export_value(
    name: &Symbol,
    value: &Expr,
    laplace: &Symbol,
    names: &mut BTreeMap<String, String>,
) -> Result<String, SpiceError> {
    export_scalar(value, laplace, names).ok_or_else(|| {
        SpiceError::Unrepresentable(format!(
            "{} has a value outside the supported scalar grammar",
            name.name()
        ))
    })
}

fn export_source(
    name: &Symbol,
    value: &Expr,
    laplace: &Symbol,
    names: &mut BTreeMap<String, String>,
) -> Result<String, SpiceError> {
    if let Some((real, imaginary)) = crate::split_complex(value)
        && !imaginary.is_zero()
    {
        if !real.is_zero() {
            return Err(SpiceError::Unrepresentable(format!(
                "{} has a phasor outside the quadrantal AC grammar",
                name.name()
            )));
        }
        let amplitude = export_value(name, &imaginary, laplace, names)?;
        return Ok(format!("AC {amplitude} 90"));
    }
    export_value(name, value, laplace, names)
}

fn component_letter(component: &Component) -> Option<char> {
    use Component::*;
    Some(match component {
        Resistor(..) => 'R',
        Capacitor { .. } => 'C',
        Inductor { .. } => 'L',
        VoltageSource(..) => 'V',
        CurrentSource(..) => 'I',
        Vcvs { .. } => 'E',
        Vccs { .. } => 'G',
        Cccs { .. } => 'F',
        Ccvs { .. } => 'H',
        IdealOpAmp { .. } => return None,
    })
}

fn export_scalar(
    value: &Expr,
    laplace: &Symbol,
    names: &mut BTreeMap<String, String>,
) -> Option<String> {
    if !value.domain_conditions().is_empty() {
        return None;
    }
    if let Some(rational) = value.as_rational() {
        let numerator = rational.numer().to_string();
        let denominator = rational.denom().to_string();
        let limit = ExprIoLimits::default().max_integer_digits;
        if numerator.trim_start_matches('-').len() > limit || denominator.len() > limit {
            return None;
        }
        return Some(if denominator == "1" {
            numerator
        } else {
            format!("{{{numerator}/{denominator}}}")
        });
    }
    let symbol = value.as_symbol()?;
    let name = symbol.name();
    if !scalar_name(name) || symbol == laplace {
        return None;
    }
    let spelling = names
        .entry(name.to_ascii_lowercase())
        .or_insert_with(|| name.into());
    (spelling == name).then(|| format!("{{{name}}}"))
}

fn deck_text(title: &str, body: &str) -> String {
    let title = title
        .split(['\r', '\n'])
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    format!("* {title}\n{body}.END\n")
}

fn is_ground(name: &str) -> bool {
    name == "0" || name.eq_ignore_ascii_case("gnd")
}

fn name_token(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_.:!$#-".contains(&byte))
}

fn scalar_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    !name.eq_ignore_ascii_case(LAPLACE)
        && bytes
            .next()
            .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

fn syntax(line: usize, message: impl Into<String>) -> SpiceError {
    SpiceError::Syntax {
        line,
        message: message.into(),
    }
}
