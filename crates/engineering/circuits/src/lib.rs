//! Exact Laplace-domain circuit analysis with unilateral initial conditions.
//!
//! MNA results retain the restrictions of their active expressions and of the
//! exact linear solve. Component immittances and initial conditions are real;
//! independent sources may carry exact Gaussian-rational phasors. Use rational
//! component values and source amplitudes.

use std::collections::{BTreeMap, BTreeSet};

use symrs::math::{SymbolicExprMatrix, SymbolicMatrixError};
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprError, ExprView, Symbol};
use thiserror::Error;

pub mod prelude;
pub mod sparse;
pub mod sweep;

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
/// A capacitor or inductor may carry a unilateral initial condition: its law is
/// `I = s C V - C v(0)` or `V = s L I - L i(0)`, respectively.
/// An ideal op-amp draws no input current and constrains its input voltage to zero;
/// its output current and voltage are determined by the surrounding circuit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Component {
    Resistor(Port, Expr),
    Capacitor {
        port: Port,
        capacitance: Expr,
        /// Initial voltage from `port.positive` to `port.negative`.
        initial_voltage: Expr,
    },
    Inductor {
        port: Port,
        inductance: Expr,
        /// Initial current from `port.positive` to `port.negative`.
        initial_current: Expr,
    },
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

/// An exact solution of the netlist's MNA system under the selected drive.
///
/// Solutions returned by [`Netlist::solve`] determine every unknown; callers that
/// need only selected readings on a singular system use [`Netlist::solve_probes`].
#[derive(Clone, Debug)]
pub struct CircuitSolution<'a> {
    netlist: &'a Netlist,
    values: Values,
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
    #[error("branch {} has a non-real impedance, gain, or initial condition", .0.name())]
    NonRealParameter(Symbol),
    #[error("the requested probe is not determined by the netlist equations")]
    NonUniqueProbe,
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
            | Self::VoltageSource(port, _)
            | Self::CurrentSource(port, _) => port,
            Self::Capacitor { port, .. } | Self::Inductor { port, .. } => port,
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
    /// Ideal op-amps expand to two unity-gain VCVS elements and one internal
    /// node; branch output currents are not retained under the original name.
    ///
    /// # Errors
    /// Rejects unsupported current controls, non-scalar or guarded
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

    /// Solves the nominal circuit exactly when the MNA system determines every unknown.
    ///
    /// A singular system is reported as underdetermined even when individual probes
    /// would be unique; use [`Self::solve_probes`] for probe-scoped determinacy.
    ///
    /// # Errors
    /// The matrix solver reports floating nodes, incompatible ideal constraints,
    /// active expressions outside the rational field, or exhausted resource limits.
    pub fn solve(&self) -> Result<CircuitSolution<'_>, CircuitError> {
        let solution = self.solve_driven(Drive::Nominal)?;
        if !solution.values.free.is_empty() {
            return Err(CircuitError::Matrix(SymbolicMatrixError::Underdetermined));
        }
        Ok(solution)
    }

    pub fn solve_probes(&self, probes: &[Probe<'_>]) -> Result<Vec<Expr>, CircuitError> {
        for probe in probes {
            self.validate_probe(*probe)?;
        }
        let solution = self.solve_driven(Drive::Nominal)?;
        probes
            .iter()
            .map(|probe| solution.read_determined(*probe))
            .collect()
    }

    /// Measures the response to a unit-amplitude independent source, with every
    /// other independent source suppressed and all dependent devices active.
    /// The ratio has the units of the output probe divided by those of the source.
    ///
    /// # Errors
    /// Returns an error for an invalid source or probe, an output that is not
    /// determined by the circuit equations, or if the solve fails.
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
        self.solve_driven(Drive::UnitSource(input))?
            .read_determined(output)
    }

    /// Driving-point impedance at an input or output port with its surrounding
    /// terminations as specified by this netlist. Independent voltage sources
    /// are shorted and independent current sources opened. A unit current is
    /// injected into the positive terminal and removed from the negative terminal.
    ///
    /// # Errors
    /// Returns an error for an unknown port node, a port voltage that is not
    /// determined by the circuit equations, or if the solve fails.
    pub fn impedance(&self, port: Port) -> Result<Expr, CircuitError> {
        let probe = Probe::Voltage(port);
        self.validate_probe(probe)?;
        self.solve_driven(Drive::PortCurrent(port))?
            .read_determined(probe)
    }

    fn solve_driven<'a>(&'a self, drive: Drive<'a>) -> Result<CircuitSolution<'a>, CircuitError> {
        let values = self.stamps(drive).solve(self.order)?;
        Ok(CircuitSolution {
            netlist: self,
            values,
            drive,
        })
    }

    fn stamps(&self, drive: Drive<'_>) -> Stamps {
        let mut stamps = Stamps::default();
        for (name, branch) in &self.branches {
            let rhs = self.law_linear(&branch.law, name, drive);
            let current = match branch.current {
                Some(index) => {
                    let current = Linear::variable(index, Expr::integer(1));
                    let lhs = match branch.law {
                        Law::Voltage(sense, ..) => self.voltage(sense, &Expr::integer(1)),
                        Law::Current(..) => current.clone(),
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
        stamps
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

    fn law_linear(&self, law: &Law, name: &Symbol, drive: Drive<'_>) -> Linear {
        self.linear_term(law.term(), name, drive)
            .offset(law.offset())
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

    fn probe_linear(&self, probe: Probe<'_>, drive: Drive<'_>) -> Result<Linear, CircuitError> {
        self.validate_probe(probe)?;
        Ok(match probe {
            Probe::Voltage(port) => self.voltage(port, &Expr::integer(1)),
            Probe::Current(name) => {
                let branch = &self.branches[name];
                match branch.current {
                    Some(index) => Linear::variable(index, Expr::integer(1)),
                    None => self.law_linear(&branch.law, name, drive),
                }
            }
        })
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
        self.netlist
            .probe_linear(probe, self.drive)
            .expect("probe was validated before reading")
            .evaluate(&self.values)
    }

    fn read_determined(&self, probe: Probe<'_>) -> Result<Expr, CircuitError> {
        let linear = self.netlist.probe_linear(probe, self.drive)?;
        if !self.values.determines(&linear) {
            return Err(CircuitError::NonUniqueProbe);
        }
        Ok(linear.evaluate(&self.values))
    }
}

#[derive(Clone, Debug)]
struct Branch {
    declaration: Component,
    law: Law,
    current: Option<usize>,
}

/// Either `I = term + offset` or `V(sense) = term + offset`. Ordinarily the voltage
/// constraint senses the output port; an ideal op-amp senses its inputs.
#[derive(Clone, Debug)]
enum Law {
    Current(Term, Expr),
    Voltage(Port, Term, Expr),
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

/// Particular MNA values plus the real nullspace basis of a singular system.
#[derive(Clone, Debug)]
struct Values {
    real: SymbolicExprMatrix,
    imaginary: Option<SymbolicExprMatrix>,
    free: Vec<Vec<(usize, Expr)>>,
    conditions: Vec<DomainCondition>,
}

impl Values {
    fn unique(real: SymbolicExprMatrix, imaginary: Option<SymbolicExprMatrix>) -> Self {
        let mut conditions = real.domain_conditions().to_vec();
        if let Some(imaginary) = &imaginary {
            conditions.extend(imaginary.domain_conditions().iter().cloned());
        }
        Self {
            real,
            imaginary,
            free: Vec::new(),
            conditions,
        }
    }

    fn determines(&self, linear: &Linear) -> bool {
        self.free.iter().all(|vector| {
            Expr::add(linear.terms.iter().filter_map(|(column, coefficient)| {
                vector
                    .iter()
                    .find(|(index, _)| index == column)
                    .map(|(_, value)| Expr::mul([coefficient.clone(), value.clone()]))
            }))
            .is_zero()
        })
    }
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

        let zero = || Expr::integer(0);
        let law = match &component {
            Resistor(port, resistance) => {
                require_real(name, resistance)?;
                Current(Across(*port, Expr::pow(resistance.clone(), -1)?), zero())
            }
            Capacitor {
                port,
                capacitance,
                initial_voltage,
            } => {
                require_real(name, capacitance)?;
                require_real(name, initial_voltage)?;
                Current(
                    Across(*port, Expr::mul([s.clone(), capacitance.clone()])),
                    Expr::mul([
                        Expr::integer(-1),
                        capacitance.clone(),
                        initial_voltage.clone(),
                    ]),
                )
            }
            Inductor {
                port,
                inductance,
                initial_current,
            } => {
                require_real(name, inductance)?;
                require_real(name, initial_current)?;
                Voltage(
                    *port,
                    Through(name.clone(), Expr::mul([s.clone(), inductance.clone()])),
                    Expr::mul([
                        Expr::integer(-1),
                        inductance.clone(),
                        initial_current.clone(),
                    ]),
                )
            }
            VoltageSource(port, value) => Voltage(*port, Source(value.clone()), zero()),
            CurrentSource(_, value) => Current(Source(value.clone()), zero()),
            Vccs { control, gain, .. } => {
                require_real(name, gain)?;
                Current(Across(*control, gain.clone()), zero())
            }
            Vcvs {
                output,
                control,
                gain,
            } => {
                require_real(name, gain)?;
                Voltage(*output, Across(*control, gain.clone()), zero())
            }
            Cccs { control, gain, .. } => {
                require_real(name, gain)?;
                Current(Through(control.clone(), gain.clone()), zero())
            }
            Ccvs {
                output,
                control,
                gain,
            } => {
                require_real(name, gain)?;
                Voltage(*output, Through(control.clone(), gain.clone()), zero())
            }
            IdealOpAmp { input, .. } => Voltage(*input, Zero, zero()),
        };
        Ok(Self {
            declaration: component,
            law,
            current: None,
        })
    }

    fn ports(&self) -> impl Iterator<Item = Port> {
        let sense = match self.law {
            Law::Voltage(port, ..) => Some(port),
            Law::Current(..) => None,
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
            Self::Current(term, _) | Self::Voltage(_, term, _) => term,
        }
    }

    fn offset(&self) -> &Expr {
        match self {
            Self::Current(_, offset) | Self::Voltage(_, _, offset) => offset,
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

    fn offset(mut self, value: &Expr) -> Self {
        if !value.is_zero() {
            self.constant = Some(match self.constant {
                Some(constant) => Expr::add([constant, value.clone()]),
                None => value.clone(),
            });
        }
        self
    }

    fn evaluate(self, values: &Values) -> Expr {
        let (mut real, mut imaginary) = match &self.constant {
            Some(constant) => match split_complex(constant) {
                Some(parts) => parts,
                None => (constant.clone(), Expr::integer(0)),
            },
            None => (Expr::integer(0), Expr::integer(0)),
        };
        for (index, coefficient) in &self.terms {
            let value = values
                .real
                .entry(*index, 0)
                .expect("MNA variable is in the solution column");
            real = Expr::add([real, Expr::mul([coefficient.clone(), value])]);
            if let Some(matrix) = &values.imaginary {
                let value = matrix
                    .entry(*index, 0)
                    .expect("MNA variable is in the solution column");
                imaginary = Expr::add([imaginary, Expr::mul([coefficient.clone(), value])]);
            }
        }
        let value = if imaginary.is_zero() {
            real
        } else {
            Expr::add([real, Expr::mul([imaginary_unit(), imaginary])])
        };
        value.with_conditions(values.conditions.iter().cloned())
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

    fn solve(self, order: usize) -> Result<Values, CircuitError> {
        let mut real_rhs = Vec::new();
        let mut imaginary_rhs = Vec::new();
        for (row, column, value) in self.rhs {
            let (real, imaginary) =
                split_complex(&value).unwrap_or_else(|| (value.clone(), Expr::integer(0)));
            if !real.is_zero() {
                real_rhs.push((row, column, real));
            }
            if !imaginary.is_zero() {
                imaginary_rhs.push((row, column, imaginary));
            }
        }
        let lhs = SymbolicExprMatrix::from_triplets(order, order, self.lhs.clone())?;
        if imaginary_rhs.is_empty() {
            let real = SymbolicExprMatrix::from_triplets(order, 1, real_rhs.clone())?;
            return match lhs.solve(&real) {
                Ok(real_values) => Ok(Values::unique(real_values, None)),
                Err(SymbolicMatrixError::Underdetermined) => {
                    parametric_values(order, &self.lhs, &real_rhs, &imaginary_rhs)
                }
                Err(error) => Err(error.into()),
            };
        }
        let combined_entries = real_rhs.iter().cloned().chain(
            imaginary_rhs
                .iter()
                .map(|(row, _, value)| (*row, 1, value.clone())),
        );
        let combined_rhs = SymbolicExprMatrix::from_triplets(order, 2, combined_entries)?;
        match lhs.solve(&combined_rhs) {
            Ok(solution) => {
                let mut real_entries = Vec::with_capacity(order);
                let mut imag_entries = Vec::with_capacity(order);
                for row in 0..order {
                    let re = solution.entry(row, 0)?;
                    if !re.is_zero() {
                        real_entries.push((row, 0, re));
                    }
                    let im = solution.entry(row, 1)?;
                    if !im.is_zero() {
                        imag_entries.push((row, 0, im));
                    }
                }
                let real_values = SymbolicExprMatrix::from_triplets(order, 1, real_entries)?;
                let imag_values = SymbolicExprMatrix::from_triplets(order, 1, imag_entries)?;
                Ok(Values::unique(real_values, Some(imag_values)))
            }
            Err(SymbolicMatrixError::Underdetermined) => {
                parametric_values(order, &self.lhs, &real_rhs, &imaginary_rhs)
            }
            Err(error) => Err(error.into()),
        }
    }
}

fn signed(value: &Expr, sign: i32) -> Expr {
    if sign == 1 {
        value.clone()
    } else {
        Expr::mul([Expr::integer(-1), value.clone()])
    }
}

fn require_real(name: &Symbol, value: &Expr) -> Result<(), CircuitError> {
    if has_imaginary_unit(value) {
        Err(CircuitError::NonRealParameter(name.clone()))
    } else {
        Ok(())
    }
}

fn imaginary_unit() -> Expr {
    Expr::exact_constant(ExactConstant::ImaginaryUnit)
}

fn has_imaginary_unit(expr: &Expr) -> bool {
    expr.subexprs().any(|node| {
        matches!(
            node.view(),
            ExprView::Function { function, args }
                if args.is_empty() && function.name() == ExactConstant::ImaginaryUnit.name()
        )
    })
}

/// Splits a source value into `(real, imaginary)` for the Gaussian-rational field.
fn split_complex(expr: &Expr) -> Option<(Expr, Expr)> {
    let (real, imaginary) = split_complex_value(expr)?;
    let conditions = expr.domain_conditions().to_vec();
    Some((
        real.with_conditions(conditions.clone()),
        imaginary.with_conditions(conditions),
    ))
}

fn split_complex_value(expr: &Expr) -> Option<(Expr, Expr)> {
    match expr.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => Some((expr.clone(), Expr::integer(0))),
        ExprView::Function { function, args }
            if args.is_empty() && function.name() == ExactConstant::ImaginaryUnit.name() =>
        {
            Some((Expr::integer(0), Expr::integer(1)))
        }
        ExprView::Add(terms) => {
            let mut parts = (Expr::integer(0), Expr::integer(0));
            for term in terms {
                parts = complex_add(parts, split_complex_value(term)?);
            }
            Some(parts)
        }
        ExprView::Mul(factors) => {
            let mut parts = (Expr::integer(1), Expr::integer(0));
            for factor in factors {
                parts = complex_mul(parts, split_complex_value(factor)?);
            }
            Some(parts)
        }
        ExprView::Pow { base, exponent } => {
            let exponent: i32 = exponent.to_string().parse().ok()?;
            complex_pow(split_complex_value(base)?, exponent)
        }
        ExprView::RationalPow { .. } => None,
        ExprView::Function { .. } => None,
    }
}

fn complex_add(
    (left_real, left_imaginary): (Expr, Expr),
    (right_real, right_imaginary): (Expr, Expr),
) -> (Expr, Expr) {
    (
        Expr::add([left_real, right_real]),
        Expr::add([left_imaginary, right_imaginary]),
    )
}

fn complex_mul(
    (left_real, left_imaginary): (Expr, Expr),
    (right_real, right_imaginary): (Expr, Expr),
) -> (Expr, Expr) {
    let real = Expr::add([
        Expr::mul([left_real.clone(), right_real.clone()]),
        Expr::mul([
            Expr::integer(-1),
            Expr::mul([left_imaginary.clone(), right_imaginary.clone()]),
        ]),
    ]);
    let imaginary = Expr::add([
        Expr::mul([left_real, right_imaginary]),
        Expr::mul([left_imaginary, right_real]),
    ]);
    (real, imaginary)
}

fn complex_pow(base: (Expr, Expr), exponent: i32) -> Option<(Expr, Expr)> {
    if exponent == 0 {
        return Some((Expr::integer(1), Expr::integer(0)));
    }
    let mut remaining = exponent.unsigned_abs();
    let mut factor = if exponent < 0 {
        complex_inverse(base)?
    } else {
        base
    };
    let mut result = (Expr::integer(1), Expr::integer(0));
    while remaining > 0 {
        if remaining & 1 == 1 {
            result = complex_mul(result, factor.clone());
        }
        remaining >>= 1;
        if remaining > 0 {
            factor = complex_mul(factor.clone(), factor);
        }
    }
    Some(result)
}

fn complex_inverse((real, imaginary): (Expr, Expr)) -> Option<(Expr, Expr)> {
    let norm = Expr::add([
        Expr::mul([real.clone(), real.clone()]),
        Expr::mul([imaginary.clone(), imaginary.clone()]),
    ]);
    let inverse = Expr::pow(norm, -1).ok()?;
    Some((
        Expr::mul([real, inverse.clone()]),
        Expr::mul([Expr::integer(-1), imaginary, inverse]),
    ))
}

/// Builds a particular solution and nullspace basis from an augmented RREF.
fn parametric_values(
    order: usize,
    lhs: &[(usize, usize, Expr)],
    real_rhs: &[(usize, usize, Expr)],
    imaginary_rhs: &[(usize, usize, Expr)],
) -> Result<Values, CircuitError> {
    let rhs_columns = 1 + usize::from(!imaginary_rhs.is_empty());
    let entries = lhs
        .iter()
        .cloned()
        .chain(
            real_rhs
                .iter()
                .map(|(row, _, value)| (*row, order, value.clone())),
        )
        .chain(
            imaginary_rhs
                .iter()
                .map(|(row, _, value)| (*row, order + 1, value.clone())),
        );
    let augmented = SymbolicExprMatrix::from_triplets(order, order + rhs_columns, entries)?;
    let reduced = augmented.rref()?;
    if reduced
        .pivot_columns()
        .iter()
        .any(|column| *column >= order)
    {
        return Err(CircuitError::Matrix(SymbolicMatrixError::Inconsistent));
    }
    let matrix = reduced.matrix();
    let pivots = reduced.pivot_columns();
    let mut real = vec![Expr::integer(0); order];
    let mut imaginary = vec![Expr::integer(0); order];
    for (row, column) in pivots.iter().enumerate() {
        real[*column] = matrix.entry(row, order)?;
        if rhs_columns == 2 {
            imaginary[*column] = matrix.entry(row, order + 1)?;
        }
    }
    let mut free = Vec::new();
    for column in 0..order {
        if pivots.contains(&column) {
            continue;
        }
        let mut vector = vec![(column, Expr::integer(1))];
        for (row, pivot) in pivots.iter().enumerate() {
            let value = matrix.entry(row, column)?;
            if !value.is_zero() {
                vector.push((*pivot, Expr::mul([Expr::integer(-1), value])));
            }
        }
        free.push(vector);
    }
    Ok(Values {
        real: column_matrix(real)?,
        imaginary: (rhs_columns == 2)
            .then(|| column_matrix(imaginary))
            .transpose()?,
        free,
        conditions: reduced.domain_conditions().to_vec(),
    })
}

fn column_matrix(values: Vec<Expr>) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
    let rows = values.len();
    SymbolicExprMatrix::from_triplets(
        rows,
        1,
        values
            .into_iter()
            .enumerate()
            .filter_map(|(row, value)| (!value.is_zero()).then_some((row, 0, value))),
    )
}

#[cfg(test)]
mod tests;
