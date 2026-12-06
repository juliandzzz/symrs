//! OpenQASM interchange for the statically allocated, unitary circuit subset.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_core::{ExactConstant, Expr, ExprView};
use thiserror::Error;

use super::circuit::{Circuit, CircuitError, Gate};
use super::spectrum::Phase;

const MAX_SOURCE_BYTES: usize = 2 * 1024 * 1024;
const MAX_ANGLE_BYTES: usize = 4096;
const MAX_EXACT_BITS: u64 = 1000;
const MAX_EXPONENT: u32 = 64;

/// An OpenQASM program or circuit is outside the supported exact subset.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum QasmError {
    /// A malformed token or one not allowed in its current context.
    #[error("OpenQASM byte {offset}: expected {expected}")]
    Syntax {
        offset: usize,
        expected: &'static str,
    },
    /// A statement, declaration, or operation outside the supported subset.
    #[error("unsupported OpenQASM construct {construct:?} at byte {offset}")]
    Unsupported { offset: usize, construct: String },
    /// An angle cannot be represented without discarding information.
    #[error("cannot represent an exact OpenQASM angle: {reason}")]
    Angle { reason: &'static str },
    /// Input or output exceeded an interchange resource bound.
    #[error("OpenQASM exceeds the interchange {resource} limit")]
    Limit { resource: &'static str },
    /// The imported operation violates a circuit invariant.
    #[error(transparent)]
    Circuit(#[from] CircuitError),
}

impl Circuit {
    /// Exports a unitary circuit as OpenQASM 3.0 with `stdgates.inc`.
    ///
    /// Free angle parameters become `input float[64]` declarations. Numbers are
    /// written without rounding in the source; an external implementation still
    /// uses its usual floating-point or hardware precision.
    ///
    /// # Errors
    /// Returns an error for guarded expressions, invalid OpenQASM identifiers,
    /// unsupported angle algebra, or interchange size limits.
    pub fn to_openqasm3(&self) -> Result<String, QasmError> {
        let phase = self.global_phase_expression();
        if !phase.domain_conditions().is_empty() {
            return Err(QasmError::Angle {
                reason: "parameter domain conditions are not representable",
            });
        }
        Phase::check_input(&phase).map_err(CircuitError::from)?;
        let mut parameters = BTreeSet::new();
        let phase = (!phase.is_zero())
            .then(|| render_angle(&phase, &mut parameters))
            .transpose()?;
        let mut operations = Vec::with_capacity(self.gates().len());
        let mut angle_bytes = phase.as_ref().map_or(0, String::len);
        let gates: Vec<_> = self.gates().collect();
        let mut remaining = gates.as_slice();
        while let [gate, ..] = remaining {
            let (name, angle, first, second) = match remaining {
                [
                    Gate::Cnot(a, b),
                    Gate::Cnot(c, d),
                    Gate::Cnot(e, f),
                    rest @ ..,
                ] if (a, b) == (d, c) && (a, b) == (e, f) => {
                    remaining = rest;
                    ("swap", None, *a, Some(*b))
                }
                [_, rest @ ..] => {
                    remaining = rest;
                    gate_parts(gate)
                }
                [] => unreachable!("at least one gate remains"),
            };
            let angle = angle
                .map(|expr| render_angle(expr, &mut parameters))
                .transpose()?;
            angle_bytes += angle.as_ref().map_or(0, String::len);
            check_limit(angle_bytes, MAX_SOURCE_BYTES, "program size")?;
            operations.push((name, angle, first, second));
        }
        let register = if parameters.contains("q") {
            (0..)
                .map(|index| format!("q_{index}"))
                .find(|name| !parameters.contains(name.as_str()))
                .expect("a finite parameter set cannot exhaust register names")
        } else {
            String::from("q")
        };
        let mut output = String::from("OPENQASM 3.0;\ninclude \"stdgates.inc\";\n");
        for parameter in parameters {
            writeln!(output, "input float[64] {parameter};").expect("writing to String");
            check_limit(output.len(), MAX_SOURCE_BYTES, "program size")?;
        }
        if self.qubit_count() != 0 {
            writeln!(output, "qubit[{}] {register};", self.qubit_count())
                .expect("writing to String");
        }
        if let Some(phase) = phase {
            writeln!(output, "gphase({phase});").expect("writing to String");
        }
        for (name, angle, first, second) in operations {
            output.push_str(name);
            if let Some(angle) = angle {
                write!(output, "({angle})").expect("writing to String");
            }
            write!(output, " {register}[{first}]").expect("writing to String");
            if let Some(second) = second {
                write!(output, ", {register}[{second}]").expect("writing to String");
            }
            output.push_str(";\n");
            check_limit(output.len(), MAX_SOURCE_BYTES, "program size")?;
        }
        check_limit(output.len(), MAX_SOURCE_BYTES, "program size")?;
        Ok(output)
    }

    /// Imports a straight-line OpenQASM 3.0/3.1 or 2.0 unitary circuit.
    ///
    /// Uses standard gate meanings, indexed or broadcast register operands,
    /// and exact arithmetic for declared real inputs, decimal literals, and
    /// built-in real constants. `swap` is represented by three CNOTs, and OpenQASM
    /// 3 `U` by two phase gates and `ry`, preserving its full unitary. OpenQASM
    /// 2.0 `qelib1.inc` uses `rz` as a phase gate, unlike OpenQASM 3 `rz`. An
    /// omitted version selects OpenQASM 3.
    /// Declaration statements must precede gates. Register names and input
    /// declarations unused by the circuit are not retained. Angle expressions
    /// support addition, subtraction, multiplication, division by nonzero
    /// rationals, and small positive integer powers.
    ///
    /// # Errors
    /// Returns an error for invalid syntax, unsupported operations (including
    /// measurement and control flow), unrepresentable angles, or circuit limits.
    pub fn from_openqasm3(source: &str) -> Result<Self, QasmError> {
        let mut parser = Parser::new(source)?;
        let mut circuit = Self::new(parser.preamble()?)?;
        let mut phases = Vec::new();
        while let Some(instruction) = parser.instruction()? {
            match instruction {
                Instruction::Gates(gates) => {
                    for gate in gates {
                        circuit.push(gate)?;
                    }
                }
                Instruction::GlobalPhase(phase) => phases.push(phase),
            }
        }
        if !phases.is_empty() {
            circuit.add_global_phase(Expr::add(phases))?;
        }
        Ok(circuit)
    }
}

fn gate_parts(gate: &Gate) -> (&'static str, Option<&Expr>, usize, Option<usize>) {
    match gate {
        Gate::H(q) => ("h", None, *q, None),
        Gate::X(q) => ("x", None, *q, None),
        Gate::Y(q) => ("y", None, *q, None),
        Gate::Z(q) => ("z", None, *q, None),
        Gate::Cnot(a, b) => ("cx", None, *a, Some(*b)),
        Gate::Cz(a, b) => ("cz", None, *a, Some(*b)),
        Gate::Rx(q, angle) => ("rx", Some(angle), *q, None),
        Gate::Ry(q, angle) => ("ry", Some(angle), *q, None),
        Gate::Rz(q, angle) => ("rz", Some(angle), *q, None),
        Gate::Phase(q, angle) => {
            for (name, divisor) in [("s", 2), ("sdg", -2), ("t", 4), ("tdg", -4)] {
                if *angle == pi_fraction(divisor) {
                    return (name, None, *q, None);
                }
            }
            ("p", Some(angle), *q, None)
        }
        Gate::CRz(a, b, angle) => ("crz", Some(angle), *a, Some(*b)),
    }
}

fn render_angle(expr: &Expr, parameters: &mut BTreeSet<String>) -> Result<String, QasmError> {
    let mut output = String::new();
    write_angle(expr, parameters, &mut output, 0)?;
    Ok(output)
}

fn write_angle(
    expr: &Expr,
    parameters: &mut BTreeSet<String>,
    output: &mut String,
    depth: usize,
) -> Result<(), QasmError> {
    check_limit(depth, 64, "angle nesting")?;
    match expr.view() {
        ExprView::Rational(r) => {
            check_rational_size(r)?;
            // Floating literals keep division real rather than truncating in OpenQASM 3.
            if r.is_integer() {
                write!(output, "{}.0", r.numer()).expect("writing to String");
            } else {
                write!(output, "({}.0 / {}.0)", r.numer(), r.denom()).expect("writing to String");
            }
        }
        ExprView::Symbol(symbol) if available_name(symbol.name()) => {
            check_limit(symbol.name().len(), MAX_ANGLE_BYTES, "angle size")?;
            parameters.insert(symbol.name().to_owned());
            output.push_str(symbol.name());
        }
        ExprView::Symbol(_) => {
            return Err(QasmError::Angle {
                reason: "unavailable parameter name",
            });
        }
        ExprView::Function { function, args: [] } if function.name() == "Pi" => {
            output.push_str("pi");
        }
        ExprView::Function { function, args: [] } if function.name() == "E" => {
            output.push_str("euler");
        }
        ExprView::Add(terms) | ExprView::Mul(terms) => {
            let separator = if matches!(expr.view(), ExprView::Add(_)) {
                " + "
            } else {
                " * "
            };
            output.push('(');
            for (i, term) in terms.iter().enumerate() {
                if i != 0 {
                    output.push_str(separator);
                }
                write_angle(term, parameters, output, depth + 1)?;
            }
            output.push(')');
        }
        ExprView::Pow { base, exponent } => {
            let n = exponent
                .to_u32()
                .filter(|n| (1..=MAX_EXPONENT).contains(n))
                .ok_or(QasmError::Angle {
                    reason: "requires a small positive integer power",
                })?;
            output.push_str("((");
            write_angle(base, parameters, output, depth + 1)?;
            write!(output, ") ** {n})").expect("writing to String");
        }
        _ => {
            return Err(QasmError::Angle {
                reason: "unsupported expression algebra",
            });
        }
    }
    check_limit(output.len(), MAX_ANGLE_BYTES, "angle size")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Version {
    Two,
    Three,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Token<'a> {
    Word(&'a str),
    Number(&'a str),
    Quoted(&'a str),
    Symbol(char),
    Power,
    End,
}

enum Instruction {
    Gates(Vec<Gate>),
    GlobalPhase(Expr),
}

struct Parser<'a> {
    source: &'a str,
    cursor: usize,
    offset: usize,
    next: Token<'a>,
    version: Version,
    registers: BTreeMap<&'a str, Operand>,
    parameters: BTreeSet<&'a str>,
    qubits: usize,
    phase_bytes: usize,
}

impl<'a> Parser<'a> {
    fn new(source: &'a str) -> Result<Self, QasmError> {
        check_limit(source.len(), MAX_SOURCE_BYTES, "program size")?;
        let mut parser = Self {
            source,
            cursor: 0,
            offset: 0,
            next: Token::End,
            version: Version::Three,
            registers: BTreeMap::new(),
            parameters: BTreeSet::new(),
            qubits: 0,
            phase_bytes: 0,
        };
        parser.advance()?;
        Ok(parser)
    }

    fn preamble(&mut self) -> Result<usize, QasmError> {
        if self.eat(Token::Word("OPENQASM"))? {
            self.version = match self.next {
                Token::Number("3.0" | "3.1" | "3") => Version::Three,
                Token::Number("2.0") => Version::Two,
                _ => return Err(self.syntax("OpenQASM version 3.0, 3.1 or 2.0")),
            };
            self.advance()?;
            self.expect(Token::Symbol(';'), "`;`")?;
        }
        self.declarations()?;
        Ok(self.qubits)
    }

    fn instruction(&mut self) -> Result<Option<Instruction>, QasmError> {
        if self.next == Token::End {
            return Ok(None);
        }
        let offset = self.offset;
        let name = self.word()?;
        let name = if name == "ctrl" && self.version == Version::Three {
            self.expect(Token::Symbol('@'), "`@` after `ctrl`")?;
            match self.word()? {
                "x" => "cx",
                "z" => "cz",
                "rz" => "crz",
                "gphase" => "p",
                unsupported => return Err(self.unsupported(unsupported, offset)),
            }
        } else {
            name
        };
        let instruction = if self.version == Version::Three && name == "gphase" {
            let angle = self.angle()?;
            self.phase_bytes += self.offset - offset;
            check_limit(self.phase_bytes, MAX_ANGLE_BYTES * 4, "global phase size")?;
            Instruction::GlobalPhase(angle)
        } else {
            Instruction::Gates(self.gate(name, offset)?)
        };
        self.expect(Token::Symbol(';'), "`;`")?;
        Ok(Some(instruction))
    }

    fn declarations(&mut self) -> Result<(), QasmError> {
        let mut included = false;
        loop {
            match self.next {
                Token::Word("include") if !included => {
                    self.advance()?;
                    let standard = match self.version {
                        Version::Two => "qelib1.inc",
                        Version::Three => "stdgates.inc",
                    };
                    if let Token::Quoted(path) = self.next
                        && path != standard
                    {
                        return Err(self.unsupported(path, self.offset));
                    }
                    self.expect(Token::Quoted(standard), "the standard gate include")?;
                    included = true;
                }
                Token::Word("input") if self.version == Version::Three => {
                    self.advance()?;
                    self.expect(Token::Word("float"), "an input of type float or float[64]")?;
                    if let Some(width) = self.bracketed_usize()?
                        && width != 64
                    {
                        return Err(self.syntax("float[64] precision"));
                    }
                    let parameter = self.new_name()?;
                    self.parameters.insert(parameter);
                }
                Token::Word("qubit") if self.version == Version::Three => {
                    self.advance()?;
                    let width = self.bracketed_usize()?;
                    let name = self.new_name()?;
                    self.declare_register(name, width)?;
                }
                Token::Word("qreg") => {
                    self.advance()?;
                    let name = self.new_name()?;
                    let width = self.bracketed_usize()?;
                    if self.version == Version::Two && width.is_none() {
                        return Err(self.syntax("a qreg width in brackets"));
                    }
                    self.declare_register(name, width)?;
                }
                _ => return Ok(()),
            }
            self.expect(Token::Symbol(';'), "`;`")?;
        }
    }

    fn new_name(&mut self) -> Result<&'a str, QasmError> {
        let offset = self.offset;
        let name = self.word()?;
        if !available_name(name)
            || self.registers.contains_key(name)
            || self.parameters.contains(name)
        {
            return Err(QasmError::Syntax {
                offset,
                expected: "a fresh, non-reserved declaration name",
            });
        }
        Ok(name)
    }

    fn declare_register(&mut self, name: &'a str, width: Option<usize>) -> Result<(), QasmError> {
        let register = match width {
            Some(0) => return Err(self.syntax("a nonzero qubit register width")),
            Some(width) => Operand::Register {
                first: self.qubits,
                width,
            },
            None => Operand::Wire(self.qubits),
        };
        self.qubits = self
            .qubits
            .checked_add(width.unwrap_or(1))
            .ok_or_else(|| self.syntax("a bounded qubit count"))?;
        self.registers.insert(name, register);
        Ok(())
    }

    fn gate(&mut self, name: &str, offset: usize) -> Result<Vec<Gate>, QasmError> {
        match name {
            "h" => self.single(Gate::H),
            "x" => self.single(Gate::X),
            "y" => self.single(Gate::Y),
            "z" => self.single(Gate::Z),
            "s" => self.single(|q| Gate::Phase(q, pi_fraction(2))),
            "sdg" => self.single(|q| Gate::Phase(q, pi_fraction(-2))),
            "t" => self.single(|q| Gate::Phase(q, pi_fraction(4))),
            "tdg" => self.single(|q| Gate::Phase(q, pi_fraction(-4))),
            "cx" => self.pair(|a, b| [Gate::Cnot(a, b)]),
            "CX" if self.version == Version::Two => self.pair(|a, b| [Gate::Cnot(a, b)]),
            "cz" => self.pair(|a, b| [Gate::Cz(a, b)]),
            "swap" => self.pair(|a, b| [Gate::Cnot(a, b), Gate::Cnot(b, a), Gate::Cnot(a, b)]),
            "U" if self.version == Version::Three => self.universal_gate(),
            "rx" | "ry" | "rz" | "p" | "phase" | "u1" => {
                let gate = match (name, self.version) {
                    ("rx", _) => Gate::Rx,
                    ("ry", _) => Gate::Ry,
                    ("rz", Version::Three) => Gate::Rz,
                    _ => Gate::Phase,
                };
                let angle = self.angle()?;
                self.single(|q| gate(q, angle.clone()))
            }
            "crz" => {
                let angle = self.angle()?;
                self.pair(|a, b| [Gate::CRz(a, b, angle.clone())])
            }
            _ => Err(self.unsupported(name, offset)),
        }
    }

    fn universal_gate(&mut self) -> Result<Vec<Gate>, QasmError> {
        self.expect(Token::Symbol('('), "`(` before U angles")?;
        let start = self.offset;
        let theta = self.angle_argument(start)?;
        self.expect(Token::Symbol(','), "`,` after U theta")?;
        let phi = self.angle_argument(start)?;
        self.expect(Token::Symbol(','), "`,` after U phi")?;
        let lambda = self.angle_argument(start)?;
        self.expect(Token::Symbol(')'), "`)` after U angles")?;
        // U(θ, φ, λ) = P(φ) Ry(θ) P(λ), including global phase.
        self.single_sequence(|q| {
            [
                Gate::Phase(q, lambda.clone()),
                Gate::Ry(q, theta.clone()),
                Gate::Phase(q, phi.clone()),
            ]
        })
    }

    fn single(&mut self, gate: impl Fn(usize) -> Gate) -> Result<Vec<Gate>, QasmError> {
        self.single_sequence(|q| [gate(q)])
    }

    fn single_sequence<const N: usize>(
        &mut self,
        gates: impl Fn(usize) -> [Gate; N],
    ) -> Result<Vec<Gate>, QasmError> {
        let target = self.operand()?;
        Ok((0..target.width().unwrap_or(1))
            .flat_map(|i| gates(target.wire(i)))
            .collect())
    }

    fn pair<const N: usize>(
        &mut self,
        gate: impl Fn(usize, usize) -> [Gate; N],
    ) -> Result<Vec<Gate>, QasmError> {
        let first = self.operand()?;
        self.expect(Token::Symbol(','), "`,`")?;
        let second = self.operand()?;
        if let (Some(a), Some(b)) = (first.width(), second.width())
            && a != b
        {
            return Err(self.syntax("equal-width broadcast registers"));
        }
        Ok((0..first.width().or(second.width()).unwrap_or(1))
            .flat_map(|i| gate(first.wire(i), second.wire(i)))
            .collect())
    }

    fn operand(&mut self) -> Result<Operand, QasmError> {
        let offset = self.offset;
        let name = self.word()?;
        let register = *self.registers.get(name).ok_or(QasmError::Syntax {
            offset,
            expected: "a declared qubit or register",
        })?;
        match self.bracketed_usize()? {
            None => Ok(register),
            Some(index) if register.width().is_some_and(|width| index < width) => {
                Ok(Operand::Wire(register.wire(index)))
            }
            Some(_) => Err(QasmError::Syntax {
                offset,
                expected: "an in-range register index",
            }),
        }
    }

    fn angle(&mut self) -> Result<Expr, QasmError> {
        self.expect(Token::Symbol('('), "an angle in parentheses")?;
        let start = self.offset;
        let angle = self.angle_argument(start)?;
        self.expect(Token::Symbol(')'), "`)`")?;
        Ok(angle)
    }

    fn angle_argument(&mut self, start: usize) -> Result<Expr, QasmError> {
        let angle = self.expression(start, 0, 0)?.expr;
        check_limit(self.offset - start, MAX_ANGLE_BYTES, "angle size")?;
        Ok(angle)
    }

    fn expression(&mut self, start: usize, min_bp: u8, depth: usize) -> Result<Number, QasmError> {
        check_limit(depth, 256, "angle nesting")?;
        check_limit(self.offset - start, MAX_ANGLE_BYTES, "angle size")?;
        let mut lhs = match self.next {
            Token::Symbol('-') => {
                self.advance()?;
                let rhs = self.expression(start, 5, depth + 1)?;
                Number {
                    expr: Expr::mul([Expr::integer(-1), rhs.expr]),
                    integer: rhs.integer,
                }
            }
            Token::Symbol('(') => {
                self.advance()?;
                let value = self.expression(start, 0, depth + 1)?;
                self.expect(Token::Symbol(')'), "`)`")?;
                value
            }
            Token::Number(text) => {
                let value = decimal(text, self.version, self.offset)?;
                self.advance()?;
                value
            }
            Token::Word(name) => {
                let expr = match name {
                    "pi" => Expr::exact_constant(ExactConstant::Pi),
                    "π" if self.version == Version::Three => {
                        Expr::exact_constant(ExactConstant::Pi)
                    }
                    "tau" | "τ" if self.version == Version::Three => {
                        Expr::mul([Expr::integer(2), Expr::exact_constant(ExactConstant::Pi)])
                    }
                    "euler" | "ℇ" if self.version == Version::Three => {
                        Expr::exact_constant(ExactConstant::EulerNumber)
                    }
                    _ if self.parameters.contains(name) => Expr::symbol(name),
                    _ => return Err(self.syntax("a real constant or declared input parameter")),
                };
                self.advance()?;
                Number {
                    expr,
                    integer: false,
                }
            }
            _ => return Err(self.syntax("a real angle expression")),
        };
        loop {
            let op = self.next;
            let (left_bp, right_bp) = match op {
                Token::Symbol('+' | '-') => (1, 2),
                Token::Symbol('*' | '/') => (3, 4),
                Token::Power if self.version == Version::Three => (6, 6),
                Token::Symbol('^') if self.version == Version::Two => (6, 6),
                _ => break,
            };
            if left_bp < min_bp {
                break;
            }
            let offset = self.offset;
            self.advance()?;
            let rhs = self.expression(start, right_bp, depth + 1)?;
            lhs = lhs.combine(op, rhs, offset)?;
        }
        Ok(lhs)
    }

    fn bracketed_usize(&mut self) -> Result<Option<usize>, QasmError> {
        if !self.eat(Token::Symbol('['))? {
            return Ok(None);
        }
        let Token::Number(text) = self.next else {
            return Err(self.syntax("a nonnegative decimal integer"));
        };
        let number = text
            .parse()
            .map_err(|_| self.syntax("a bounded nonnegative decimal integer"))?;
        self.advance()?;
        self.expect(Token::Symbol(']'), "`]`")?;
        Ok(Some(number))
    }

    fn word(&mut self) -> Result<&'a str, QasmError> {
        let Token::Word(name) = self.next else {
            return Err(self.syntax("an identifier"));
        };
        self.advance()?;
        Ok(name)
    }

    fn expect(&mut self, token: Token<'a>, expected: &'static str) -> Result<(), QasmError> {
        if !self.eat(token)? {
            return Err(self.syntax(expected));
        }
        Ok(())
    }

    fn eat(&mut self, token: Token<'a>) -> Result<bool, QasmError> {
        if self.next != token {
            return Ok(false);
        }
        self.advance()?;
        Ok(true)
    }

    fn advance(&mut self) -> Result<(), QasmError> {
        (self.next, self.offset) = lex(self.source, &mut self.cursor)?;
        Ok(())
    }

    fn syntax(&self, expected: &'static str) -> QasmError {
        QasmError::Syntax {
            offset: self.offset,
            expected,
        }
    }

    fn unsupported(&self, construct: &str, offset: usize) -> QasmError {
        QasmError::Unsupported {
            offset,
            construct: construct.into(),
        }
    }
}

#[derive(Clone, Copy)]
enum Operand {
    Wire(usize),
    Register { first: usize, width: usize },
}

impl Operand {
    fn width(self) -> Option<usize> {
        match self {
            Self::Wire(_) => None,
            Self::Register { width, .. } => Some(width),
        }
    }

    fn wire(self, index: usize) -> usize {
        match self {
            Self::Wire(q) => q,
            Self::Register { first, .. } => first + index,
        }
    }
}

struct Number {
    expr: Expr,
    integer: bool,
}

impl Number {
    fn combine(self, op: Token<'_>, rhs: Self, offset: usize) -> Result<Self, QasmError> {
        let integer = self.integer && rhs.integer;
        let expr = match op {
            Token::Symbol('+') => Expr::add([self.expr, rhs.expr]),
            Token::Symbol('-') => Expr::add([self.expr, Expr::mul([Expr::integer(-1), rhs.expr])]),
            Token::Symbol('*') => Expr::mul([self.expr, rhs.expr]),
            Token::Symbol('/') => {
                let denominator =
                    rhs.expr
                        .as_rational()
                        .filter(|d| !d.is_zero())
                        .ok_or(QasmError::Syntax {
                            offset,
                            expected: "a nonzero rational divisor",
                        })?;
                let quotient = Expr::mul([
                    self.expr,
                    Expr::from_normalized_rational(denominator.recip()),
                ]);
                if integer {
                    Expr::integer(
                        quotient
                            .as_rational()
                            .expect("integer operands")
                            .to_integer(),
                    )
                } else {
                    quotient
                }
            }
            Token::Power | Token::Symbol('^') => {
                let exponent = rhs
                    .expr
                    .as_rational()
                    .filter(|r| r.is_integer())
                    .and_then(|r| r.numer().to_u32())
                    .filter(|n| (1..=MAX_EXPONENT).contains(n))
                    .ok_or(QasmError::Syntax {
                        offset,
                        expected: "a small positive integer exponent",
                    })?;
                Expr::pow(self.expr, exponent).expect("positive integer powers are defined")
            }
            _ => unreachable!("binding power is defined only for the supported angle operators"),
        };
        if let Some(r) = expr.as_rational() {
            check_rational_size(r)?;
        }
        Ok(Self { expr, integer })
    }
}

fn decimal(text: &str, version: Version, offset: usize) -> Result<Number, QasmError> {
    check_limit(text.len(), MAX_ANGLE_BYTES, "angle size")?;
    let (mantissa, exponent) = match text.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => {
            let exponent: i32 = exponent.parse().map_err(|_| QasmError::Syntax {
                offset,
                expected: "a bounded decimal exponent",
            })?;
            check_limit(exponent.unsigned_abs() as usize, 300, "decimal exponent")?;
            (mantissa, Some(exponent))
        }
        None => (text, None),
    };
    let (whole, fractional) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = format!("{whole}{fractional}");
    let numerator: BigInt = digits.parse().expect("the lexer guarantees decimal digits");
    let scale = fractional.len() as i32 - exponent.unwrap_or(0);
    let power = BigInt::from(10).pow(scale.unsigned_abs());
    let rational = if scale >= 0 {
        BigRational::new(numerator, power)
    } else {
        BigRational::from_integer(numerator * power)
    };
    check_rational_size(&rational)?;
    Ok(Number {
        expr: Expr::from_normalized_rational(rational),
        integer: version == Version::Three && exponent.is_none() && !mantissa.contains('.'),
    })
}

fn check_rational_size(value: &BigRational) -> Result<(), QasmError> {
    if value.numer().bits().max(value.denom().bits()) > MAX_EXACT_BITS {
        return Err(QasmError::Limit {
            resource: "exact angle number",
        });
    }
    Ok(())
}

fn lex<'a>(source: &'a str, cursor: &mut usize) -> Result<(Token<'a>, usize), QasmError> {
    loop {
        let tail = &source[*cursor..];
        let tail = tail.trim_start_matches([' ', '\t', '\r', '\n']);
        *cursor = source.len() - tail.len();
        if tail.starts_with("//") {
            *cursor += tail.find(['\r', '\n']).unwrap_or(tail.len());
        } else if let Some(comment) = tail.strip_prefix("/*") {
            *cursor += comment.find("*/").ok_or(QasmError::Syntax {
                offset: *cursor,
                expected: "a closing `*/`",
            })? + 4;
        } else {
            break;
        }
    }
    let offset = *cursor;
    let tail = &source[offset..];
    let Some(c) = tail.chars().next() else {
        return Ok((Token::End, offset));
    };
    let (token, size) = match c {
        'a'..='z' | 'A'..='Z' | '_' => {
            let size = tail.bytes().take_while(|b| identifier_byte(*b)).count();
            (Token::Word(&tail[..size]), size)
        }
        'π' | 'τ' | 'ℇ' => (Token::Word(&tail[..c.len_utf8()]), c.len_utf8()),
        '0'..='9' | '.' => {
            let size = decimal_length(tail).ok_or(QasmError::Syntax {
                offset,
                expected: "a decimal number",
            })?;
            (Token::Number(&tail[..size]), size)
        }
        '"' | '\'' => {
            let rest = &tail[1..];
            let size = rest
                .find([c, '\t', '\r', '\n'])
                .filter(|&i| rest[i..].starts_with(c))
                .ok_or(QasmError::Syntax {
                    offset,
                    expected: "a closing include quote",
                })?;
            (Token::Quoted(&rest[..size]), size + 2)
        }
        '*' if tail.starts_with("**") => (Token::Power, 2),
        _ => (Token::Symbol(c), c.len_utf8()),
    };
    *cursor += size;
    Ok((token, offset))
}

fn decimal_length(source: &str) -> Option<usize> {
    let bytes = source.as_bytes();
    let digit_count = |start: usize| {
        bytes[start..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count()
    };
    let mut n = digit_count(0);
    if bytes.get(n) == Some(&b'.') {
        let fractional = digit_count(n + 1);
        if n == 0 && fractional == 0 {
            return None;
        }
        n += 1 + fractional;
    }
    if matches!(bytes.get(n), Some(b'e' | b'E')) {
        n += 1;
        if matches!(bytes.get(n), Some(b'+' | b'-')) {
            n += 1;
        }
        let exponent = digit_count(n);
        if exponent == 0 {
            return None;
        }
        n += exponent;
    }
    Some(n)
}

fn identifier_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn available_name(name: &str) -> bool {
    const RESERVED: &str = concat!(
        "OPENQASM include defcalgrammar def cal defcal gate extern box let break continue if else ",
        "end return for while in switch case default nop pragma input output const readonly mutable ",
        "qreg qubit creg bool bit int uint float angle complex array void duration stretch gphase ",
        "inv pow ctrl negctrl durationof delay reset measure barrier im true false pi tau euler ",
        "sin cos tan arcsin arccos arctan exp ln sqrt ceil floor mod popcount rotl rotr real imag ",
        "U CX u1 u2 u3 id h x y z s sdg t tdg sx p phase rx ry rz cx cy cz cp crx cry crz ch ",
        "swap ccx cswap cu cphase",
    );
    name.as_bytes()
        .first()
        .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
        && name.bytes().all(identifier_byte)
        && !RESERVED
            .split_ascii_whitespace()
            .any(|reserved| reserved == name)
}

fn pi_fraction(divisor: i32) -> Expr {
    Expr::mul([
        Expr::from_normalized_rational(BigRational::new(BigInt::one(), divisor.into())),
        Expr::exact_constant(ExactConstant::Pi),
    ])
}

fn check_limit(value: usize, maximum: usize, resource: &'static str) -> Result<(), QasmError> {
    if value > maximum {
        return Err(QasmError::Limit { resource });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::DomainCondition;

    #[test]
    fn standard_gates_and_symbolic_global_phase_round_trip() {
        let mut circuit = Circuit::new(2).unwrap();
        let theta = Expr::symbol("theta");
        let affine = Expr::add([theta.clone(), pi_fraction(8)]);
        let angle = Expr::pow(affine, 2).unwrap();
        for gate in [
            Gate::H(0),
            Gate::X(1),
            Gate::Y(0),
            Gate::Z(1),
            Gate::Rx(0, angle),
            Gate::Ry(1, Expr::rational(-2, 5).unwrap()),
            Gate::Rz(0, pi_fraction(3)),
            Gate::Phase(1, Expr::rational(7, 11).unwrap()),
            Gate::Phase(0, pi_fraction(2)),
            Gate::Phase(1, pi_fraction(-2)),
            Gate::Phase(0, pi_fraction(4)),
            Gate::Phase(1, pi_fraction(-4)),
            Gate::Cnot(0, 1),
            Gate::Cz(1, 0),
            Gate::CRz(0, 1, pi_fraction(7)),
            Gate::Cnot(1, 0),
            Gate::Cnot(0, 1),
            Gate::Cnot(1, 0),
        ] {
            circuit.push(gate).unwrap();
        }
        circuit
            .add_global_phase(Expr::add([theta, pi_fraction(6)]))
            .unwrap();
        let source = circuit.to_openqasm3().unwrap();
        for expected in [
            "input float[64] theta;",
            "gphase(",
            "qubit[2] q;",
            "p(",
            "s q[0];",
            "sdg q[1];",
            "t q[0];",
            "tdg q[1];",
            "swap q[1], q[0];",
        ] {
            assert!(source.contains(expected), "{source} lacks {expected}");
        }
        assert_eq!(Circuit::from_openqasm3(&source), Ok(circuit));
    }

    #[test]
    fn openqasm3_universal_gate_preserves_angle_order_and_global_phase() {
        let hadamard = Circuit::from_openqasm3("OPENQASM 3.0; qubit q; U(pi/2, 0, pi) q;").unwrap();
        let mut reference = Circuit::new(1).unwrap();
        reference.push(Gate::H(0)).unwrap();
        assert_eq!(hadamard.unitary().unwrap(), reference.unitary().unwrap());

        let broadcast =
            Circuit::from_openqasm3("OPENQASM 3.0; qubit[2] q; U(pi/2, pi/2, -pi/2) q;").unwrap();
        let mut reference = Circuit::new(2).unwrap();
        reference.push(Gate::Rx(0, pi_fraction(-2))).unwrap();
        reference.push(Gate::Rx(1, pi_fraction(-2))).unwrap();
        assert_eq!(broadcast.unitary().unwrap(), reference.unitary().unwrap());
        assert!(Circuit::from_openqasm3("OPENQASM 3.0; qubit q; U(0, 0) q;").is_err());
    }

    #[test]
    fn legacy_registers_broadcast_and_preserve_qelib1_phase_conventions() {
        let source = r#"
            OPENQASM 2.0; include "qelib1.inc";
            qreg left[2]; /* offsets follow declaration order */ qreg right[2];
            h left; CX left,right; swap right[1],left[0]; // lower to three flips
            rz(pi/2) right[0]; crz(pi/3) left[1],right[1]; rx(1/2) left[0];
        "#;
        let circuit = Circuit::from_openqasm3(source).unwrap();
        assert_eq!(circuit.qubit_count(), 4);
        assert_eq!(
            circuit.gates().cloned().collect::<Vec<_>>(),
            [
                Gate::H(0),
                Gate::H(1),
                Gate::Cnot(0, 2),
                Gate::Cnot(1, 3),
                Gate::Cnot(3, 0),
                Gate::Cnot(0, 3),
                Gate::Cnot(3, 0),
                Gate::Phase(2, pi_fraction(2)),
                Gate::CRz(1, 3, pi_fraction(3)),
                Gate::Rx(0, Expr::rational(1, 2).unwrap()),
            ]
        );
        assert_eq!(
            Circuit::from_openqasm3(&circuit.to_openqasm3().unwrap()),
            Ok(circuit)
        );
    }

    #[test]
    fn real_and_integer_arithmetic_match_openqasm3_and_stay_exact() {
        let source = r#"
            OPENQASM 3.1; input float q; qubit wire; qubit[1] target;
            rx(-.12e+1 + 1/2 + 5.0/3 + π/4 + (q - 3.0)**2) wire;
            ctrl @ rz(-2.0**2) wire, target[0];
            ctrl @ gphase(pi/4) wire; gphase(tau); gphase(pi/2);
        "#;
        let circuit = Circuit::from_openqasm3(source).unwrap();
        let angle = Expr::add([
            Expr::rational(7, 15).unwrap(),
            pi_fraction(4),
            Expr::pow(Expr::add([Expr::symbol("q"), Expr::integer(-3)]), 2).unwrap(),
        ]);
        assert_eq!(
            circuit.gates().cloned().collect::<Vec<_>>(),
            [
                Gate::Rx(0, angle),
                Gate::CRz(0, 1, Expr::integer(-4)),
                Gate::Phase(0, pi_fraction(4)),
            ]
        );
        assert_eq!(circuit.global_phase_expression(), pi_fraction(2));
        let output = circuit.to_openqasm3().unwrap();
        assert!(output.contains("input float[64] q;"));
        assert!(output.contains("qubit[2] q_0;"));
        assert_eq!(Circuit::from_openqasm3(&output), Ok(circuit));
    }

    #[test]
    fn zero_and_idle_widths_and_global_phase_survive_round_trip() {
        for width in [0, 64] {
            let mut circuit = Circuit::new(width).unwrap();
            circuit.add_global_phase(pi_fraction(8)).unwrap();
            let output = circuit.to_openqasm3().unwrap();
            assert!(!output.contains("qubit[0]"));
            assert_eq!(Circuit::from_openqasm3(&output), Ok(circuit));
        }
    }

    #[test]
    fn unsupported_or_invalid_source_is_not_partially_interpreted() {
        for source in [
            "OPENQASM 4.0;",
            r#"include "vendor.inc"; qubit r;"#,
            "qubit[0] r;",
            "qubit[65] r;",
            "qubit[1] r; x r[1];",
            "qubit r; cx r,r;",
            "qubit r; y r",
            "qubit r; measure r;",
            "qubit r; h r; reset r;",
            "qubit r; y no_such_register;",
            "qubit r; y r; /*",
            "qubit r; rx(theta) r;",
            "qubit r; rx(1/0) r;",
            "qubit r; rx(1e+) r;",
            "qubit[1] a; qubit[2] b; cz a,b;",
            "input float[32] theta; qubit r; rx(theta) r;",
            "input angle theta; qubit r; rx(theta) r;",
            "qubit r; ctrl @ gphase(pi/4);",
        ] {
            assert!(
                Circuit::from_openqasm3(source).is_err(),
                "accepted {source}"
            );
        }
    }

    #[test]
    fn export_refuses_to_drop_detached_guards_or_rename_symbols() {
        let mut circuit = Circuit::new(1).unwrap();
        let guarded_zero =
            Expr::integer(0).with_domain_condition(DomainCondition::NonZero(Expr::symbol("theta")));
        circuit.add_global_phase(guarded_zero).unwrap();
        assert!(matches!(
            circuit.to_openqasm3(),
            Err(QasmError::Angle { .. })
        ));
        for unsupported in [
            Expr::symbol("angle"),
            Expr::symbol("a-b"),
            Expr::apply("f", [Expr::symbol("a")]),
        ] {
            let mut circuit = Circuit::new(1).unwrap();
            circuit.push(Gate::Rx(0, unsupported)).unwrap();
            assert!(matches!(
                circuit.to_openqasm3(),
                Err(QasmError::Angle { .. })
            ));
        }
    }

    #[test]
    fn import_keeps_circuit_limits_after_gate_lowering() {
        let source = format!("qubit[2] r; {}", "swap r[0],r[1];".repeat(1366));
        assert!(matches!(
            Circuit::from_openqasm3(&source),
            Err(QasmError::Circuit(CircuitError::GateLimit))
        ));
        let source = format!("qubit r; rx({}1{}) r;", "(".repeat(257), ")".repeat(257));
        assert!(matches!(
            Circuit::from_openqasm3(&source),
            Err(QasmError::Limit {
                resource: "angle nesting"
            })
        ));
    }
}
