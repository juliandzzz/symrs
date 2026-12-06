//! Laplace-domain modified nodal analysis and sensitivity.

use std::collections::{BTreeMap, BTreeSet};

use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use symrs::{Expr, RationalFunction, Symbol};
use symrs_circuits as c;

use crate::coerce::{Scalar, Variable};

use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, symbol_latex};
use crate::display::{html, svg};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Component>()?;
    module.add_class::<Probe>()?;
    module.add_class::<Netlist>()?;
    module.add_class::<SpiceNetlist>()?;
    Ok(())
}

/// An ideal linear circuit element. Each terminal pair is (positive, negative); 0 is ground.
#[pyclass(frozen, module = "symrs.systems")]
struct Component(c::Component);

#[pymethods]
impl Component {
    #[staticmethod]
    fn resistor(terminals: (u32, u32), value: Scalar) -> Self {
        Self(c::Component::Resistor(port(terminals), value.0))
    }

    #[staticmethod]
    #[pyo3(signature = (terminals, value, initial_voltage=None))]
    fn capacitor(terminals: (u32, u32), value: Scalar, initial_voltage: Option<Scalar>) -> Self {
        Self(c::Component::Capacitor {
            port: port(terminals),
            capacitance: value.0,
            initial_voltage: initial_voltage.map_or_else(|| Expr::integer(0), |x| x.0),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (terminals, value, initial_current=None))]
    fn inductor(terminals: (u32, u32), value: Scalar, initial_current: Option<Scalar>) -> Self {
        Self(c::Component::Inductor {
            port: port(terminals),
            inductance: value.0,
            initial_current: initial_current.map_or_else(|| Expr::integer(0), |x| x.0),
        })
    }

    #[staticmethod]
    fn voltage_source(terminals: (u32, u32), value: Scalar) -> Self {
        Self(c::Component::VoltageSource(port(terminals), value.0))
    }

    #[staticmethod]
    fn current_source(terminals: (u32, u32), value: Scalar) -> Self {
        Self(c::Component::CurrentSource(port(terminals), value.0))
    }

    #[staticmethod]
    fn vccs(output: (u32, u32), control: (u32, u32), gain: Scalar) -> Self {
        Self(c::Component::Vccs {
            output: port(output),
            control: port(control),
            gain: gain.0,
        })
    }

    #[staticmethod]
    fn vcvs(output: (u32, u32), control: (u32, u32), gain: Scalar) -> Self {
        Self(c::Component::Vcvs {
            output: port(output),
            control: port(control),
            gain: gain.0,
        })
    }

    #[staticmethod]
    fn cccs(output: (u32, u32), control: Variable, gain: Scalar) -> Self {
        Self(c::Component::Cccs {
            output: port(output),
            control: control.0,
            gain: gain.0,
        })
    }

    #[staticmethod]
    fn ccvs(output: (u32, u32), control: Variable, gain: Scalar) -> Self {
        Self(c::Component::Ccvs {
            output: port(output),
            control: control.0,
            gain: gain.0,
        })
    }

    #[staticmethod]
    fn ideal_opamp(output: (u32, u32), input: (u32, u32)) -> Self {
        Self(c::Component::IdealOpAmp {
            output: port(output),
            input: port(input),
        })
    }
}

/// An exact voltage or oriented branch-current measurement.
#[pyclass(frozen, module = "symrs.systems")]
struct Probe(ProbeTarget);

#[pymethods]
impl Probe {
    #[staticmethod]
    #[pyo3(signature = (positive, negative=0))]
    fn voltage(positive: u32, negative: u32) -> Self {
        Self(ProbeTarget::Voltage(port((positive, negative))))
    }

    #[staticmethod]
    fn current(branch: Variable) -> Self {
        Self(ProbeTarget::Current(branch.0))
    }
}

/// Linear Laplace-domain netlist with named branches.
#[pyclass(frozen, module = "symrs.systems")]
struct Netlist {
    circuit: c::Netlist,
}

#[pymethods]
impl Netlist {
    #[new]
    #[pyo3(signature = (components, laplace=None))]
    fn new(
        py: Python<'_>,
        components: Vec<(Variable, PyRef<'_, Component>)>,
        laplace: Option<Variable>,
    ) -> PyResult<Self> {
        let components: Vec<_> = components
            .into_iter()
            .map(|(name, component)| (name.0, component.0.clone()))
            .collect();
        let laplace = laplace.map_or_else(|| Symbol::new("s"), |x| x.0);
        let circuit = py.detach(|| c::Netlist::new(&laplace, components).map_err(symrs_error))?;
        Ok(Self { circuit })
    }

    fn _repr_svg_(&self) -> String {
        let routes = circuit_routes(&self.circuit);
        let terminals: BTreeSet<_> = routes
            .iter()
            .flat_map(|(port, _, _)| {
                let (positive, negative) = port.terminals();
                [positive, negative]
            })
            .collect();
        let node_indices: BTreeMap<_, _> = terminals
            .into_iter()
            .enumerate()
            .map(|(index, node)| (node, index))
            .collect();
        let labels: Vec<_> = node_indices
            .keys()
            .map(|node| {
                if *node == c::Node::GROUND {
                    "0 (ground)".into()
                } else {
                    node.label().to_string()
                }
            })
            .collect();
        let edges: Vec<_> = routes
            .into_iter()
            .map(|(port, label, arrow)| {
                let (positive, negative) = port.terminals();
                (
                    node_indices[&positive],
                    node_indices[&negative],
                    label,
                    arrow,
                )
            })
            .collect();
        svg::directed_graph_svg(
            "Netlist: branches and voltage-sense arrows",
            &labels,
            &edges,
            &[],
        )
    }

    fn _repr_html_(&self) -> String {
        let card = html::card(
            "Netlist",
            "Exact Laplace-domain circuit",
            &[(
                "Laplace variable",
                inline_math(&symbol_latex(self.circuit.laplace().name())),
            )],
        );
        let rows: Vec<_> = self
            .circuit
            .components()
            .map(|(name, component)| component_row(name, component))
            .collect();
        let table = html::table(
            &[
                "Branch",
                "Component",
                "Positive",
                "Negative",
                "Value / gain",
                "Initial condition",
                "Control",
            ],
            &rows,
        );
        format!("{card}{table}")
    }

    /// Parse a SPICE deck with exact component values and named nodes.
    #[staticmethod]
    fn from_spice(py: Python<'_>, text: &str) -> PyResult<SpiceNetlist> {
        py.detach(|| {
            c::Netlist::from_spice(text)
                .map(SpiceNetlist)
                .map_err(symrs_error)
        })
    }

    /// Export to SPICE, raising ValueError if the circuit is not representable.
    fn to_spice(&self, py: Python<'_>, title: &str) -> PyResult<String> {
        py.detach(|| self.circuit.try_to_spice(title).map_err(symrs_error))
    }

    /// Solves once and returns nominal readings in probe order.
    ///
    /// Raises ValueError if a requested reading depends on a free MNA variable.
    fn solve(&self, py: Python<'_>, probes: Vec<PyRef<'_, Probe>>) -> PyResult<Vec<PyExpr>> {
        let probes: Vec<_> = probes.iter().map(|probe| probe.0.clone()).collect();
        py.detach(|| {
            let native: Vec<_> = probes.iter().map(ProbeTarget::as_native).collect();
            self.circuit
                .solve_probes(&native)
                .map(|values| values.into_iter().map(PyExpr::from_expr).collect())
                .map_err(symrs_error)
        })
    }

    fn transfer_function(
        &self,
        py: Python<'_>,
        input: Variable,
        output: &Probe,
    ) -> PyResult<PyExpr> {
        py.detach(|| {
            self.circuit
                .transfer_function(&input.0, output.0.as_native())
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn port_impedance(&self, py: Python<'_>, terminals: (u32, u32)) -> PyResult<PyExpr> {
        py.detach(|| {
            self.circuit
                .impedance(port(terminals))
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    /// Returns normalized log-magnitude and phase sensitivity for the selected response.
    fn bode_sensitivity(
        &self,
        py: Python<'_>,
        input: Variable,
        output: &Probe,
        frequency: Variable,
        parameter: Variable,
    ) -> PyResult<(PyExpr, PyExpr)> {
        py.detach(|| {
            let transfer = self
                .circuit
                .transfer_function(&input.0, output.0.as_native())
                .map_err(symrs_error)?;
            let response = RationalFunction::from_expr_algebraic(&transfer).map_err(symrs_error)?;
            let sensitivity = c::BodeSensitivity::from_response(
                &response,
                self.circuit.laplace(),
                &frequency.0,
                &parameter.0,
            )
            .map_err(symrs_error)?;
            Ok((
                PyExpr::from_expr(sensitivity.log_magnitude().clone()),
                PyExpr::from_expr(sensitivity.phase_radians().clone()),
            ))
        })
    }
}

fn circuit_routes(circuit: &c::Netlist) -> Vec<(c::Port, String, svg::Arrow)> {
    let components = circuit.components();
    let mut routes = Vec::with_capacity(components.len());
    for (name, component) in components {
        let name = name.name();
        let (_, _, _, control) = component_display(component);
        let label = match &control {
            Some(measurement @ ControlMeasurement::Current(_)) => {
                format!("{name}: senses {}", measurement.label())
            }
            Some(ControlMeasurement::Voltage(_)) | None => name.to_owned(),
        };
        routes.push((component.output(), label, svg::Arrow::Undirected));
        if let Some(measurement @ ControlMeasurement::Voltage(port)) = control {
            routes.push((
                port,
                format!("{name}: senses {}", measurement.label()),
                svg::Arrow::Directed,
            ));
        }
    }
    routes
}

fn component_row(name: &Symbol, component: &c::Component) -> Vec<String> {
    let (positive, negative) = component.output().terminals();
    let (kind, value, initial, control) = component_display(component);
    vec![
        name.name().into(),
        kind.into(),
        positive.label().to_string(),
        negative.label().to_string(),
        value.map_or_else(String::new, |expr| inline_math(&latex(expr))),
        initial.map_or_else(String::new, |expr| inline_math(&latex(expr))),
        control.map_or_else(String::new, |measurement| measurement.label()),
    ]
}

fn component_display(
    component: &c::Component,
) -> (
    &'static str,
    Option<&Expr>,
    Option<&Expr>,
    Option<ControlMeasurement<'_>>,
) {
    use ControlMeasurement::{Current, Voltage};

    match component {
        c::Component::Resistor(_, value) => ("Resistor", Some(value), None, None),
        c::Component::Capacitor {
            capacitance,
            initial_voltage,
            ..
        } => (
            "Capacitor",
            Some(capacitance),
            (!initial_voltage.is_zero()).then_some(initial_voltage),
            None,
        ),
        c::Component::Inductor {
            inductance,
            initial_current,
            ..
        } => (
            "Inductor",
            Some(inductance),
            (!initial_current.is_zero()).then_some(initial_current),
            None,
        ),
        c::Component::VoltageSource(_, value) => ("Voltage source", Some(value), None, None),
        c::Component::CurrentSource(_, value) => ("Current source", Some(value), None, None),
        c::Component::Vccs { control, gain, .. } => {
            ("VCCS", Some(gain), None, Some(Voltage(*control)))
        }
        c::Component::Vcvs { control, gain, .. } => {
            ("VCVS", Some(gain), None, Some(Voltage(*control)))
        }
        c::Component::Cccs { control, gain, .. } => {
            ("CCCS", Some(gain), None, Some(Current(control)))
        }
        c::Component::Ccvs { control, gain, .. } => {
            ("CCVS", Some(gain), None, Some(Current(control)))
        }
        c::Component::IdealOpAmp { input, .. } => {
            ("Ideal op-amp", None, None, Some(Voltage(*input)))
        }
    }
}

enum ControlMeasurement<'a> {
    Voltage(c::Port),
    Current(&'a Symbol),
}

impl ControlMeasurement<'_> {
    fn label(&self) -> String {
        match self {
            Self::Voltage(port) => {
                let (positive, negative) = port.terminals();
                format!("V({}, {})", positive.label(), negative.label())
            }
            Self::Current(branch) => format!("I({})", branch.name()),
        }
    }
}

/// Parsed SPICE deck with named nodes, declared parameters, and an exact MNA netlist.
#[pyclass(frozen, module = "symrs.circuits")]
struct SpiceNetlist(c::SpiceNetlist);

#[pymethods]
impl SpiceNetlist {
    #[getter]
    fn title(&self) -> &str {
        self.0.title()
    }

    /// Parameter declarations keyed by lowercase name, before alias substitution.
    #[getter]
    fn params(&self) -> BTreeMap<String, PyExpr> {
        self.0
            .params()
            .iter()
            .map(|(name, value)| (name.clone(), PyExpr::from_expr(value.clone())))
            .collect()
    }

    /// Symbol used for the Laplace variable in the compiled circuit.
    #[getter]
    fn laplace(&self) -> &str {
        self.0.laplace().name()
    }

    /// The compiled circuit for Laplace-domain transfer, impedance, and sensitivity.
    #[getter]
    fn netlist(&self) -> Netlist {
        Netlist {
            circuit: self.0.netlist().clone(),
        }
    }

    /// Look up a node label, ignoring case. Both 0 and gnd are ground.
    fn node(&self, name: &str) -> PyResult<u32> {
        self.0
            .node(name)
            .map(c::Node::label)
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }

    /// Look up the original spelling of a node name from its label.
    fn node_name(&self, node: u32) -> PyResult<&str> {
        self.0
            .node_name(c::Node::new(node))
            .ok_or_else(|| PyKeyError::new_err(node))
    }

    /// Look up an independent source name as spelled in the deck, ignoring case.
    fn source(&self, name: &str) -> PyResult<&str> {
        self.0
            .source(name)
            .map(Symbol::name)
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }

    /// Export the deck with its named nodes and parameters, using its title by default.
    #[pyo3(signature = (title=None))]
    fn to_spice(&self, py: Python<'_>, title: Option<&str>) -> String {
        py.detach(|| self.0.to_spice(title.unwrap_or_else(|| self.0.title())))
    }
}

#[derive(Clone)]
enum ProbeTarget {
    Voltage(c::Port),
    Current(Symbol),
}

impl ProbeTarget {
    fn as_native(&self) -> c::Probe<'_> {
        match self {
            Self::Voltage(port) => c::Probe::Voltage(*port),
            Self::Current(branch) => c::Probe::Current(branch),
        }
    }
}

fn port((positive, negative): (u32, u32)) -> c::Port {
    c::Port::new(c::Node::new(positive), c::Node::new(negative))
}
