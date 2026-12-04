//! Exact, zero-initial-condition circuit analysis in the Laplace domain.
//!
//! MNA results retain the restrictions of their active expressions and of the
//! exact linear solve. Use rational component values and source amplitudes.

use std::collections::{BTreeMap, BTreeSet};

use symrs::math::{SymbolicExprMatrix, SymbolicMatrixError};
use symrs_core::{Expr, ExprError, Symbol};
use thiserror::Error;

mod sensitivity;
pub use sensitivity::{BodeSensitivity, SensitivityError, normalized_sensitivity};

mod spice;
pub use spice::{SpiceError, SpiceNetlist};

/// Maximum number of branches accepted in a netlist.
pub const MAX_COMPONENTS: usize = 256;

/// Circuit node label. Labels need not be contiguous; zero denotes ground.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Node(u32);

/// Ordered terminals for a voltage difference or a positive-to-negative current.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Port {
    positive: Node,
    negative: Node,
}

/// Linear two-terminal branches and ideal controlled devices.
/// All output branch currents point from the positive to the negative terminal.
/// An ideal op-amp draws no input current and constrains its input voltage to zero;
/// its output current and voltage are determined by the surrounding circuit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Component {
    Resistor(Port, Expr),
    Capacitor(Port, Expr),
    Inductor(Port, Expr),
    VoltageSource(Port, Expr),
    CurrentSource(Port, Expr),
    /// Output current equals the control-port voltage times transconductance.
    Vccs {
        output: Port,
        control: Port,
        gain: Expr,
    },
    /// Output voltage equals the control-port voltage times gain.
    Vcvs {
        output: Port,
        control: Port,
        gain: Expr,
    },
    /// Output current equals the named branch current times gain.
    Cccs {
        output: Port,
        control: Symbol,
        gain: Expr,
    },
    /// Output voltage equals the named branch current times transresistance.
    Ccvs {
        output: Port,
        control: Symbol,
        gain: Expr,
    },
    IdealOpAmp {
        output: Port,
        input: Port,
    },
}

/// Observable in a solved circuit or as the output of a transfer function.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Probe<'a> {
    Voltage(Port),
    Current(&'a Symbol),
}

/// A netlist with resolved current controls and a stable MNA unknown layout.
#[derive(Clone, Debug)]
pub struct Netlist {
    nodes: BTreeMap<Node, usize>,
    branches: BTreeMap<Symbol, Branch>,
    order: usize,
    laplace: Symbol,
}

/// A linear circuit represented by a validated netlist.
pub type Circuit = Netlist;

/// Unique exact solution of the netlist under its nominal independent drives.
#[derive(Clone, Debug)]
pub struct CircuitSolution<'a> {
    netlist: &'a Netlist,
    values: SymbolicExprMatrix,
    drive: Drive<'a>,
}

/// Invalid netlist/analysis requests or a failed exact matrix operation.
#[derive(Debug, Error)]
pub enum CircuitError {
    #[error("netlist exceeds the limit of {MAX_COMPONENTS} branches")]
    ComponentLimit,
    #[error("duplicate branch {}", .0.name())]
    DuplicateBranch(Symbol),
    #[error("branch {} has coincident terminals on an output or control port", .0.name())]
    CoincidentTerminals(Symbol),
    #[error("unknown node {0:?}")]
    UnknownNode(Node),
    #[error("unknown branch {}", .0.name())]
    UnknownBranch(Symbol),
    #[error("branch {} is not an independent source", .0.name())]
    NotIndependentSource(Symbol),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

impl Node {
    pub const GROUND: Self = Self(0);

    pub const fn new(label: u32) -> Self {
        Self(label)
    }

    /// Returns this node’s numeric label; ground is zero.
    pub const fn label(self) -> u32 {
        self.0
    }
}

impl Port {
    pub const fn new(positive: Node, negative: Node) -> Self {
        Self { positive, negative }
    }

    pub const fn grounded(positive: Node) -> Self {
        Self::new(positive, Node::GROUND)
    }

    /// The positive and negative terminals, in that order.
    pub const fn terminals(self) -> (Node, Node) {
        (self.positive, self.negative)
    }

    fn incidence(self) -> [(Node, i32); 2] {
        [(self.positive, 1), (self.negative, -1)]
    }
}

impl Component {
    /// The terminals of this component’s output branch.
    pub fn output(&self) -> Port {
        match *self {
            Self::Resistor(port, _)
            | Self::Capacitor(port, _)
            | Self::Inductor(port, _)
            | Self::VoltageSource(port, _)
            | Self::CurrentSource(port, _) => port,
            Self::Vccs { output, .. }
            | Self::Vcvs { output, .. }
            | Self::Cccs { output, .. }
            | Self::Ccvs { output, .. }
            | Self::IdealOpAmp { output, .. } => output,
        }
    }
}

impl Netlist {
    /// Constructs a netlist from named branches, accepting forward current controls.
    ///
    /// The Laplace symbol is used in the capacitor and inductor laws. Resistors
    /// are modeled by their admittance `1/R`; use a zero-volt source for an ideal short.
    /// A branch output or voltage-control port must span two different nodes.
    ///
    /// # Errors
    /// Returns an error for duplicate or unresolved names, coincident branch
    /// terminals, undefined resistance inversion, or an excess branch count.
    /// Rational-field and matrix resource limits apply during analysis.
    pub fn new(
        laplace: &Symbol,
        components: impl IntoIterator<Item = (Symbol, Component)>,
    ) -> Result<Self, CircuitError> {
        let mut branches = BTreeMap::new();
        let mut nodes = BTreeSet::new();
        let laplace_expr = Expr::symbol(laplace.name());
        for (index, (name, component)) in components.into_iter().enumerate() {
            if index >= MAX_COMPONENTS {
                return Err(CircuitError::ComponentLimit);
            }
            let branch = Branch::new(&name, component, &laplace_expr)?;
            for port in branch.ports() {
                if port.positive == port.negative {
                    return Err(CircuitError::CoincidentTerminals(name));
                }
                nodes.extend([port.positive, port.negative]);
            }
            match branches.entry(name) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(branch);
                }
                std::collections::btree_map::Entry::Occupied(slot) => {
                    return Err(CircuitError::DuplicateBranch(slot.key().clone()));
                }
            }
        }
        let controlled = branches
            .values()
            .filter_map(|branch| match branch.law.term() {
                Term::Through(name, _) => Some(name.clone()),
                _ => None,
            })
            .collect::<BTreeSet<_>>();
        if let Some(name) = controlled.iter().find(|name| !branches.contains_key(*name)) {
            return Err(CircuitError::UnknownBranch(name.clone()));
        }
        nodes.remove(&Node::GROUND);
        let mut order = nodes.len();
        for (name, branch) in &mut branches {
            if controlled.contains(name) || matches!(branch.law, Law::Voltage(..)) {
                branch.current = Some(order);
                order += 1;
            }
        }
        Ok(Self {
            nodes: nodes
                .into_iter()
                .enumerate()
                .map(|(index, node)| (node, index))
                .collect(),
            branches,
            order,
            laplace: laplace.clone(),
        })
    }

    /// Returns the Laplace variable used by this circuit.
    pub fn laplace(&self) -> &Symbol {
        &self.laplace
    }

    /// The exact declarations, ordered by branch symbol.
    pub fn components(&self) -> impl ExactSizeIterator<Item = (&Symbol, &Component)> {
        self.branches
            .iter()
            .map(|(name, branch)| (name, &branch.declaration))
    }

    /// Exports a circuit with numeric node labels and a single-line title.
    ///
    /// Branch names are retained when legal and unique ignoring case, otherwise
    /// replaced consistently in declarations and control references.
    ///
    /// # Errors
    /// Rejects ideal op-amps, unsupported current controls, non-scalar or guarded
    /// values, parameter names with case collisions or conflicts with the Laplace
    /// variable, and decks exceeding the parser’s resource limits.
    pub fn try_to_spice(&self, title: &str) -> Result<String, SpiceError> {
        spice::export_netlist(
            self.branches
                .iter()
                .map(|(name, branch)| (name, &branch.declaration)),
            &self.laplace,
            title,
        )
    }

    /// Solves the nominal circuit exactly.
    ///
    /// # Errors
    /// The matrix solver reports floating nodes, incompatible ideal constraints,
    /// active expressions outside the rational field, or exhausted resource limits.
    pub fn solve(&self) -> Result<CircuitSolution<'_>, CircuitError> {
        self.solve_driven(Drive::Nominal)
    }

    /// Measures the response to a unit-amplitude independent source, with every
    /// other independent source suppressed and all dependent devices active.
    /// The ratio has the units of the output probe divided by those of the source.
    ///
    /// # Errors
    /// Returns an error for an invalid source or probe, or if the solve fails.
    pub fn transfer_function(
        &self,
        input: &Symbol,
        output: Probe<'_>,
    ) -> Result<Expr, CircuitError> {
        let (input, branch) = self.branch(input)?;
        if !matches!(branch.law.term(), Term::Source(_)) {
            return Err(CircuitError::NotIndependentSource(input.clone()));
        }
        self.validate_probe(output)?;
        Ok(self
            .solve_driven(Drive::UnitSource(input))?
            .read_probe(output))
    }

    /// Driving-point impedance at an input or output port with its surrounding
    /// terminations as specified by this netlist. Independent voltage sources
    /// are shorted and independent current sources opened. A unit current is
    /// injected into the positive terminal and removed from the negative terminal.
    ///
    /// # Errors
    /// Returns an error for an unknown port node or if the solve fails.
    pub fn impedance(&self, port: Port) -> Result<Expr, CircuitError> {
        let probe = Probe::Voltage(port);
        self.validate_probe(probe)?;
        Ok(self
            .solve_driven(Drive::PortCurrent(port))?
            .read_probe(probe))
    }

    fn solve_driven<'a>(&'a self, drive: Drive<'a>) -> Result<CircuitSolution<'a>, CircuitError> {
        let mut stamps = Stamps::default();
        for (name, branch) in &self.branches {
            let rhs = self.linear_term(branch.law.term(), name, drive);
            let current = match branch.current {
                Some(index) => {
                    let current = Linear::variable(index, Expr::integer(1));
                    let lhs = match branch.law {
                        Law::Voltage(sense, _) => self.voltage(sense, &Expr::integer(1)),
                        Law::Current(_) => current.clone(),
                    };
                    stamps.equation(index, 1, &lhs);
                    stamps.equation(index, -1, &rhs);
                    current
                }
                None => rhs,
            };
            for (row, sign) in self.incidence(branch.declaration.output()) {
                stamps.equation(row, sign, &current);
            }
        }
        if let Drive::PortCurrent(port) = drive {
            stamps.rhs.extend(
                self.incidence(port)
                    .map(|(row, sign)| (row, 0, Expr::integer(sign))),
            );
        }
        let values = stamps.solve(self.order)?;
        Ok(CircuitSolution {
            netlist: self,
            values,
            drive,
        })
    }

    fn validate_probe(&self, probe: Probe<'_>) -> Result<(), CircuitError> {
        match probe {
            Probe::Voltage(port) => {
                for (node, _) in port.incidence() {
                    if node != Node::GROUND && !self.nodes.contains_key(&node) {
                        return Err(CircuitError::UnknownNode(node));
                    }
                }
            }
            Probe::Current(name) => {
                self.branch(name)?;
            }
        }
        Ok(())
    }

    fn branch(&self, name: &Symbol) -> Result<(&Symbol, &Branch), CircuitError> {
        self.branches
            .get_key_value(name)
            .ok_or_else(|| CircuitError::UnknownBranch(name.clone()))
    }

    fn linear_term(&self, term: &Term, name: &Symbol, drive: Drive<'_>) -> Linear {
        match term {
            Term::Source(value) => Linear {
                constant: Some(match drive {
                    Drive::Nominal => value.clone(),
                    Drive::UnitSource(input) if name == input => Expr::integer(1),
                    Drive::UnitSource(_) | Drive::PortCurrent(_) => Expr::integer(0),
                }),
                ..Linear::default()
            },
            Term::Across(port, coefficient) => self.voltage(*port, coefficient),
            Term::Through(control, coefficient) => Linear::variable(
                self.branches[control]
                    .current
                    .expect("a current control has an MNA unknown"),
                coefficient.clone(),
            ),
            Term::Zero => Linear::default(),
        }
    }

    fn voltage(&self, port: Port, coefficient: &Expr) -> Linear {
        Linear {
            terms: self
                .incidence(port)
                .map(|(row, sign)| (row, signed(coefficient, sign)))
                .collect(),
            ..Linear::default()
        }
    }

    fn incidence(&self, port: Port) -> impl Iterator<Item = (usize, i32)> + '_ {
        port.incidence()
            .into_iter()
            .filter(|(node, _)| *node != Node::GROUND)
            .map(|(node, sign)| (self.nodes[&node], sign))
    }
}

impl CircuitSolution<'_> {
    /// Reads a node/port voltage or a branch current, in the probe's stated direction.
    ///
    /// # Errors
    /// Returns an error if the probe names a node or branch outside the netlist.
    pub fn measure(&self, probe: Probe<'_>) -> Result<Expr, CircuitError> {
        self.netlist.validate_probe(probe)?;
        Ok(self.read_probe(probe))
    }

    fn read_probe(&self, probe: Probe<'_>) -> Expr {
        let linear = match probe {
            Probe::Voltage(port) => self.netlist.voltage(port, &Expr::integer(1)),
            Probe::Current(name) => {
                let branch = &self.netlist.branches[name];
                match branch.current {
                    Some(index) => Linear::variable(index, Expr::integer(1)),
                    None => self
                        .netlist
                        .linear_term(branch.law.term(), name, self.drive),
                }
            }
        };
        linear.evaluate(&self.values)
    }
}

#[derive(Clone, Debug)]
struct Branch {
    declaration: Component,
    law: Law,
    current: Option<usize>,
}

/// Either I = term or the sensed voltage = term. Ordinarily the voltage
/// constraint senses the output port; an ideal op-amp senses its inputs.
#[derive(Clone, Debug)]
enum Law {
    Current(Term),
    Voltage(Port, Term),
}

#[derive(Clone, Debug)]
enum Term {
    Source(Expr),
    Across(Port, Expr),
    Through(Symbol, Expr),
    Zero,
}

#[derive(Clone, Copy, Debug)]
enum Drive<'a> {
    Nominal,
    UnitSource(&'a Symbol),
    PortCurrent(Port),
}

#[derive(Clone, Default)]
struct Linear {
    terms: Vec<(usize, Expr)>,
    constant: Option<Expr>,
}

#[derive(Default)]
struct Stamps {
    lhs: Vec<(usize, usize, Expr)>,
    rhs: Vec<(usize, usize, Expr)>,
}

impl Branch {
    fn new(name: &Symbol, component: Component, s: &Expr) -> Result<Self, CircuitError> {
        use Component::*;
        use Law::{Current, Voltage};
        use Term::{Across, Source, Through, Zero};

        let law = match &component {
            Resistor(port, r) => Current(Across(*port, Expr::pow(r.clone(), -1)?)),
            Capacitor(port, c) => Current(Across(*port, Expr::mul([s.clone(), c.clone()]))),
            Inductor(port, l) => Voltage(
                *port,
                Through(name.clone(), Expr::mul([s.clone(), l.clone()])),
            ),
            VoltageSource(port, value) => Voltage(*port, Source(value.clone())),
            CurrentSource(_, value) => Current(Source(value.clone())),
            Vccs { control, gain, .. } => Current(Across(*control, gain.clone())),
            Vcvs {
                output,
                control,
                gain,
            } => Voltage(*output, Across(*control, gain.clone())),
            Cccs { control, gain, .. } => Current(Through(control.clone(), gain.clone())),
            Ccvs {
                output,
                control,
                gain,
            } => Voltage(*output, Through(control.clone(), gain.clone())),
            IdealOpAmp { input, .. } => Voltage(*input, Zero),
        };
        Ok(Self {
            declaration: component,
            law,
            current: None,
        })
    }

    fn ports(&self) -> impl Iterator<Item = Port> {
        let sense = match self.law {
            Law::Voltage(port, _) => Some(port),
            Law::Current(_) => None,
        };
        let control = match self.law.term() {
            Term::Across(port, _) => Some(*port),
            _ => None,
        };
        [Some(self.declaration.output()), sense, control]
            .into_iter()
            .flatten()
    }
}

impl Law {
    fn term(&self) -> &Term {
        match self {
            Self::Current(term) | Self::Voltage(_, term) => term,
        }
    }
}

impl Linear {
    fn variable(index: usize, coefficient: Expr) -> Self {
        Self {
            terms: vec![(index, coefficient)],
            constant: None,
        }
    }

    fn evaluate(self, values: &SymbolicExprMatrix) -> Expr {
        Expr::add(self.constant.into_iter().chain(self.terms.into_iter().map(
            |(index, coefficient)| {
                let value = values
                    .entry(index, 0)
                    .expect("MNA variable is in the solution column");
                Expr::mul([coefficient, value])
            },
        )))
        .with_conditions(values.domain_conditions().iter().cloned())
    }
}

impl Stamps {
    /// Adds the given signed linear form to one equation, moving constants to the RHS.
    fn equation(&mut self, row: usize, sign: i32, form: &Linear) {
        self.lhs.extend(
            form.terms
                .iter()
                .map(|(column, value)| (row, *column, signed(value, sign))),
        );
        if let Some(constant) = &form.constant {
            self.rhs.push((row, 0, signed(constant, -sign)));
        }
    }

    fn solve(self, order: usize) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
        let lhs = SymbolicExprMatrix::from_triplets(order, order, self.lhs)?;
        let rhs = SymbolicExprMatrix::from_triplets(order, 1, self.rhs)?;
        lhs.solve(&rhs)
    }
}

fn signed(value: &Expr, sign: i32) -> Expr {
    if sign == 1 {
        value.clone()
    } else {
        Expr::mul([Expr::integer(-1), value.clone()])
    }
}

#[cfg(test)]
mod tests;
