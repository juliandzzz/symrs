//! Pauli and stabilizer operations, dense simulation, and ZX contraction.

use std::collections::BTreeMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_quantum::qinfo::{LogicalBasis, circuit as c, qec, stabilizer as st, zx};

use crate::coerce::{Rows, Scalar, Variable, expressions, matrix, matrix_rows};
use crate::core::PyExpr;
use crate::core::latex::inline_math;
use crate::display::svg::{Arrow, Spider, quantum_circuit_svg, zx_diagram_svg};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PauliString>()?;
    module.add_class::<StabilizerTableau>()?;
    module.add_class::<StabilizerCode>()?;
    module.add_class::<Circuit>()?;
    module.add_class::<ZxDiagram>()?;
    module.add_class::<ZxTCountOptimization>()?;
    Ok(())
}

/// A phased Pauli product, with qubit zero represented by the first letter.
#[pyclass(frozen, eq, module = "symrs.quantum")]
#[derive(PartialEq)]
pub(super) struct PauliString(st::PauliString);

impl From<st::PauliString> for PauliString {
    fn from(pauli: st::PauliString) -> Self {
        Self(pauli)
    }
}

#[pymethods]
impl PauliString {
    #[new]
    #[pyo3(signature = (letters, phase="1"))]
    fn new(letters: &str, phase: &str) -> PyResult<Self> {
        let letters = letters
            .chars()
            .map(|letter| match letter {
                'I' => Ok(st::Pauli::I),
                'X' => Ok(st::Pauli::X),
                'Y' => Ok(st::Pauli::Y),
                'Z' => Ok(st::Pauli::Z),
                _ => Err(PyValueError::new_err("Pauli letters must be I, X, Y, or Z")),
            })
            .collect::<PyResult<Vec<_>>>()?;
        let phase = match phase {
            "1" => st::PauliPhase::PlusOne,
            "i" => st::PauliPhase::PlusI,
            "-1" => st::PauliPhase::MinusOne,
            "-i" => st::PauliPhase::MinusI,
            _ => return Err(PyValueError::new_err("phase must be 1, i, -1, or -i")),
        };
        st::PauliString::new(&letters, phase)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn letters(&self) -> String {
        self.0.letters().map(pauli_letter).collect()
    }

    fn _repr_latex_(&self) -> String {
        let (prefix, scalar) = match self.0.phase() {
            st::PauliPhase::PlusOne => ("", "1"),
            st::PauliPhase::PlusI => (r"\mathrm{i}\,", r"\mathrm{i}"),
            st::PauliPhase::MinusOne => ("-", "-1"),
            st::PauliPhase::MinusI => (r"-\mathrm{i}\,", r"-\mathrm{i}"),
        };
        let mut letters = self.0.letters().map(pauli_letter);
        let Some(first) = letters.next() else {
            return inline_math(scalar);
        };
        let mut body = String::from(prefix);
        body.push(first);
        for letter in letters {
            body.push_str(r" \otimes ");
            body.push(letter);
        }
        inline_math(&body)
    }

    #[getter]
    fn phase(&self) -> &'static str {
        match self.0.phase() {
            st::PauliPhase::PlusOne => "1",
            st::PauliPhase::PlusI => "i",
            st::PauliPhase::MinusOne => "-1",
            st::PauliPhase::MinusI => "-i",
        }
    }

    fn __mul__(&self, other: &Self) -> PyResult<Self> {
        self.0.multiply(&other.0).map(Self).map_err(symrs_error)
    }

    fn commutes_with(&self, other: &Self) -> PyResult<bool> {
        self.0.commutes_with(&other.0).map_err(symrs_error)
    }

    #[pyo3(signature = (gate, qubit, target=None))]
    fn conjugate(&self, gate: &str, qubit: usize, target: Option<usize>) -> PyResult<Self> {
        self.0
            .conjugate(clifford(gate, qubit, target)?)
            .map(Self)
            .map_err(symrs_error)
    }
}

fn pauli_letter(letter: st::Pauli) -> char {
    match letter {
        st::Pauli::I => 'I',
        st::Pauli::X => 'X',
        st::Pauli::Y => 'Y',
        st::Pauli::Z => 'Z',
    }
}

/// Stabilizer tableau for a register initialized in |0…0⟩.
#[pyclass(module = "symrs.quantum")]
struct StabilizerTableau(st::StabilizerTableau);

#[pymethods]
impl StabilizerTableau {
    #[new]
    fn new(qubits: usize) -> PyResult<Self> {
        st::StabilizerTableau::zero(qubits)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn stabilizers(&self) -> Vec<PauliString> {
        self.0
            .stabilizers()
            .iter()
            .copied()
            .map(PauliString)
            .collect()
    }

    #[pyo3(signature = (gate, qubit, target=None))]
    fn apply(
        &mut self,
        py: Python<'_>,
        gate: &str,
        qubit: usize,
        target: Option<usize>,
    ) -> PyResult<()> {
        let gate = clifford(gate, qubit, target)?;
        py.detach(|| self.0.apply(gate).map_err(symrs_error))
    }

    /// Returns +1/-1 if deterministic, or None for equiprobable outcomes. Does not collapse the state.
    fn measurement(&self, py: Python<'_>, observable: &PauliString) -> PyResult<Option<i8>> {
        py.detach(|| {
            self.0
                .measurement(&observable.0)
                .map(|result| match result {
                    st::Measurement::PlusOne => Some(1),
                    st::Measurement::MinusOne => Some(-1),
                    st::Measurement::Random => None,
                })
                .map_err(symrs_error)
        })
    }
}

/// Common +1 eigenspace of a commuting set of signed Pauli generators.
#[pyclass(frozen, module = "symrs.quantum")]
struct StabilizerCode(qec::StabilizerCode);

#[pymethods]
impl StabilizerCode {
    #[staticmethod]
    fn from_stabilizers(
        py: Python<'_>,
        qubits: usize,
        generators: Vec<PyRef<'_, PauliString>>,
    ) -> PyResult<Self> {
        let generators: Vec<_> = generators.iter().map(|generator| generator.0).collect();
        py.detach(|| qec::StabilizerCode::from_stabilizers(qubits, &generators))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Form a CSS code from binary X and Z parity-check rows.
    #[staticmethod]
    fn from_css(
        py: Python<'_>,
        qubits: usize,
        x_checks: Vec<Vec<u8>>,
        z_checks: Vec<Vec<u8>>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let x: Vec<_> = x_checks.iter().map(Vec::as_slice).collect();
            let z: Vec<_> = z_checks.iter().map(Vec::as_slice).collect();
            qec::StabilizerCode::from_css(qubits, &x, &z)
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn qubit_count(&self) -> usize {
        self.0.qubit_count()
    }

    #[getter]
    fn logical_qubit_count(&self) -> usize {
        self.0.logical_qubit_count()
    }

    /// An independent signed generator basis, not necessarily a subset of the input.
    #[getter]
    fn stabilizers(&self) -> Vec<PauliString> {
        self.0
            .stabilizers()
            .iter()
            .copied()
            .map(PauliString)
            .collect()
    }

    /// The logical Pauli representatives, in (X, Z) pairs.
    #[getter]
    fn logical_pairs(&self) -> Vec<(PauliString, PauliString)> {
        self.0
            .logical_pairs()
            .iter()
            .map(|pair| (PauliString(*pair.x()), PauliString(*pair.z())))
            .collect()
    }

    /// Find the minimum nontrivial logical Pauli weight, or None if no qubits are encoded.
    /// The search is exponential in the worst case.
    fn distance(&self, py: Python<'_>) -> Option<usize> {
        py.detach(|| self.0.distance())
    }

    /// Export a two-round Stim memory experiment in logical X or Z basis.
    #[pyo3(signature = (basis="Z"))]
    fn to_stim(&self, py: Python<'_>, basis: &str) -> PyResult<String> {
        let basis = match basis {
            "X" => LogicalBasis::X,
            "Z" => LogicalBasis::Z,
            _ => return Err(PyValueError::new_err("logical basis must be X or Z")),
        };
        Ok(py.detach(|| self.0.to_stim_with_basis(basis)))
    }
}

/// Time-ordered symbolic circuit with little-endian qubit indices and angles in radians.
#[pyclass(module = "symrs.quantum")]
struct Circuit(c::Circuit);

#[pymethods]
impl Circuit {
    #[new]
    fn new(qubits: usize) -> PyResult<Self> {
        c::Circuit::new(qubits).map(Self).map_err(symrs_error)
    }

    fn _repr_svg_(&self) -> String {
        let gates: Vec<_> = self.0.gates().map(circuit_gate_label).collect();
        let phase = self.0.global_phase_expression();
        let title = if phase.is_zero() {
            "Circuit".to_owned()
        } else {
            format!("Circuit — global phase exp(i·({phase}))")
        };
        quantum_circuit_svg(&title, self.0.qubit_count(), &gates)
    }

    #[getter]
    fn qubit_count(&self) -> usize {
        self.0.qubit_count()
    }

    #[getter]
    fn gate_count(&self) -> usize {
        self.0.gates().len()
    }

    fn h(&mut self, qubit: usize) -> PyResult<()> {
        self.0.push(c::Gate::H(qubit)).map_err(symrs_error)
    }

    fn x(&mut self, qubit: usize) -> PyResult<()> {
        self.0.push(c::Gate::X(qubit)).map_err(symrs_error)
    }

    fn y(&mut self, qubit: usize) -> PyResult<()> {
        self.0.push(c::Gate::Y(qubit)).map_err(symrs_error)
    }

    fn z(&mut self, qubit: usize) -> PyResult<()> {
        self.0.push(c::Gate::Z(qubit)).map_err(symrs_error)
    }

    fn cnot(&mut self, control: usize, target: usize) -> PyResult<()> {
        self.0
            .push(c::Gate::Cnot(control, target))
            .map_err(symrs_error)
    }

    fn cz(&mut self, control: usize, target: usize) -> PyResult<()> {
        self.0
            .push(c::Gate::Cz(control, target))
            .map_err(symrs_error)
    }

    fn rx(&mut self, qubit: usize, angle: Scalar) -> PyResult<()> {
        self.0
            .push(c::Gate::Rx(qubit, angle.0))
            .map_err(symrs_error)
    }

    fn ry(&mut self, qubit: usize, angle: Scalar) -> PyResult<()> {
        self.0
            .push(c::Gate::Ry(qubit, angle.0))
            .map_err(symrs_error)
    }

    fn rz(&mut self, qubit: usize, angle: Scalar) -> PyResult<()> {
        self.0
            .push(c::Gate::Rz(qubit, angle.0))
            .map_err(symrs_error)
    }

    fn phase(&mut self, qubit: usize, angle: Scalar) -> PyResult<()> {
        self.0
            .push(c::Gate::Phase(qubit, angle.0))
            .map_err(symrs_error)
    }

    fn crz(&mut self, control: usize, target: usize, angle: Scalar) -> PyResult<()> {
        self.0
            .push(c::Gate::CRz(control, target, angle.0))
            .map_err(symrs_error)
    }

    fn add_global_phase(&mut self, angle: Scalar) -> PyResult<()> {
        self.0.add_global_phase(angle.0).map_err(symrs_error)
    }

    fn simplify(&self, py: Python<'_>) -> Self {
        py.detach(|| Self(self.0.simplified()))
    }

    /// Lower this circuit to an exact ZX diagram, including its global scalar.
    fn to_zx(&self, py: Python<'_>) -> PyResult<ZxDiagram> {
        py.detach(|| self.0.to_zx().map(ZxDiagram).map_err(symrs_error))
    }

    /// Export this circuit to the supported unitary subset of OpenQASM 3.0.
    fn to_openqasm3(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.0.to_openqasm3()).map_err(symrs_error)
    }

    /// Parse the supported unitary OpenQASM 3.0/3.1 or 2.0 subset, including OpenQASM 3 `U`.
    #[staticmethod]
    fn from_openqasm3(py: Python<'_>, source: &str) -> PyResult<Self> {
        py.detach(|| c::Circuit::from_openqasm3(source))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Export Clifford gates in Stim syntax, up to global phase.
    fn to_stim(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.0.to_stim()).map_err(symrs_error)
    }

    fn statevector(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.statevector().map(expressions).map_err(symrs_error))
    }

    fn unitary(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| matrix_rows(&self.0.unitary().map_err(symrs_error)?))
    }

    fn expectation(&self, py: Python<'_>, observable: Vec<Vec<Scalar>>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .expectation(&matrix(observable)?)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn parameter_shift_gradient(
        &self,
        py: Python<'_>,
        observable: Vec<Vec<Scalar>>,
        variable: Variable,
    ) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .parameter_shift_gradient(&matrix(observable)?, &variable.0)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }
}

fn circuit_gate_label(gate: &c::Gate) -> (usize, Option<usize>, String) {
    match gate {
        c::Gate::H(q) => (*q, None, "H".to_owned()),
        c::Gate::X(q) => (*q, None, "X".to_owned()),
        c::Gate::Y(q) => (*q, None, "Y".to_owned()),
        c::Gate::Z(q) => (*q, None, "Z".to_owned()),
        c::Gate::Rx(q, angle) => (*q, None, format!("Rx({angle})")),
        c::Gate::Ry(q, angle) => (*q, None, format!("Ry({angle})")),
        c::Gate::Rz(q, angle) => (*q, None, format!("Rz({angle})")),
        c::Gate::Phase(q, angle) => (*q, None, format!("P({angle})")),
        c::Gate::Cnot(control, target) => (*target, Some(*control), "X".to_owned()),
        c::Gate::Cz(control, target) => (*target, Some(*control), "Z".to_owned()),
        c::Gate::CRz(control, target, angle) => (*target, Some(*control), format!("Rz({angle})")),
    }
}

/// An exact ZX diagram obtained from a symbolic circuit.
#[pyclass(module = "symrs.quantum")]
struct ZxDiagram(zx::ZxDiagram);

#[pymethods]
impl ZxDiagram {
    #[staticmethod]
    fn from_circuit(py: Python<'_>, circuit: &Circuit) -> PyResult<Self> {
        py.detach(|| {
            zx::ZxDiagram::from_circuit(&circuit.0)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    fn _repr_svg_(&self) -> String {
        let mut positions = BTreeMap::new();
        let nodes: Vec<_> = zx_nodes(&self.0)
            .enumerate()
            .map(|(index, (id, node))| {
                positions.insert(id, index);
                node
            })
            .collect();
        let edges: Vec<_> = self
            .0
            .edges()
            .map(|([left, right], kind)| {
                let label = match kind {
                    zx::EdgeKind::Plain => String::new(),
                    zx::EdgeKind::Hadamard => String::from("H"),
                };
                (
                    positions[&left],
                    positions[&right],
                    label,
                    Arrow::Undirected,
                )
            })
            .collect();
        let title = zx_title(&self.0);
        zx_diagram_svg(&title, &nodes, &edges)
    }

    /// Export the graph in PyZX Quantomatic JSON, including its global scalar.
    fn to_pyzx_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.0.try_to_pyzx_json()).map_err(symrs_error)
    }

    /// Import Quantomatic or version 2 PyZX JSON.
    #[staticmethod]
    fn from_pyzx_json(py: Python<'_>, json: &str) -> PyResult<Self> {
        py.detach(|| zx::ZxDiagram::from_pyzx_json(json))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Rewrite in place, returning the number of steps. A failed rewrite leaves
    /// the diagram unchanged. None uses the native default budget.
    #[pyo3(signature = (max_steps=None))]
    fn simplify(&mut self, py: Python<'_>, max_steps: Option<usize>) -> PyResult<usize> {
        py.detach(|| match max_steps {
            Some(max_steps) => self.0.simplify_zx(max_steps),
            None => self.0.simplify(),
        })
        .map_err(symrs_error)
    }

    #[pyo3(signature = (max_steps=100))]
    fn simplify_zx(&mut self, py: Python<'_>, max_steps: usize) -> PyResult<usize> {
        py.detach(|| self.0.simplify_zx(max_steps).map_err(symrs_error))
    }

    fn to_matrix(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| matrix_rows(&self.0.to_matrix().map_err(symrs_error)?))
    }

    /// Count spiders whose phase is an odd multiple of pi/4.
    fn t_count(&self) -> PyResult<usize> {
        self.0.t_count().map_err(symrs_error)
    }

    /// Compare exact Clifford+T boundary tensors, including their global scalars.
    fn clifford_t_tensor_eq(&self, py: Python<'_>, rhs: &Self) -> PyResult<bool> {
        py.detach(|| self.0.clifford_t_tensor_eq(&rhs.0))
            .map_err(symrs_error)
    }

    /// Reduce the T-count in place, committing only after exact tensor certification.
    #[pyo3(signature = (max_steps=100))]
    fn optimize_t_count(
        &mut self,
        py: Python<'_>,
        max_steps: usize,
    ) -> PyResult<ZxTCountOptimization> {
        py.detach(|| self.0.optimize_t_count(max_steps))
            .map(ZxTCountOptimization)
            .map_err(symrs_error)
    }
}

/// Certified change in the T-count of a ZX diagram.
#[pyclass(frozen, module = "symrs.quantum")]
struct ZxTCountOptimization(zx::ZxTCountOptimization);

#[pymethods]
impl ZxTCountOptimization {
    #[getter]
    fn t_before(&self) -> usize {
        self.0.t_before
    }

    #[getter]
    fn t_after(&self) -> usize {
        self.0.t_after
    }

    #[getter]
    fn rewrite_steps(&self) -> usize {
        self.0.rewrite_steps
    }
}

fn zx_nodes(
    diagram: &zx::ZxDiagram,
) -> impl Iterator<Item = (zx::VertexId, (String, Spider))> + '_ {
    let inputs = diagram
        .input_vertices()
        .enumerate()
        .map(|(port, id)| (id, (format!("in {port}"), Spider::Boundary)));
    let outputs = diagram
        .output_vertices()
        .enumerate()
        .map(|(port, id)| (id, (format!("out {port}"), Spider::Boundary)));
    let spiders = diagram.spiders().map(|(id, color, phase)| {
        let (label, fill) = match color {
            zx::SpiderColor::Z => ("Z", Spider::Z),
            zx::SpiderColor::X => ("X", Spider::X),
        };
        let name = if phase.is_zero() {
            label.to_owned()
        } else {
            format!("{label}({phase})")
        };
        (id, (name, fill))
    });
    inputs.chain(outputs).chain(spiders)
}

fn zx_title(diagram: &zx::ZxDiagram) -> String {
    let (exponent, phase) = diagram.global_scalar();
    match (exponent, phase.is_zero()) {
        (0, true) => String::from("ZX diagram"),
        (0, false) => format!("ZX diagram — scalar exp(i·({phase}))"),
        (_, true) => format!("ZX diagram — scalar (√2)^{exponent}"),
        (_, false) => format!("ZX diagram — scalar (√2)^{exponent} exp(i·({phase}))"),
    }
}

fn clifford(gate: &str, qubit: usize, target: Option<usize>) -> PyResult<st::CliffordGate> {
    use st::CliffordGate as G;
    match (gate, target) {
        ("h", None) => Ok(G::H(qubit)),
        ("s", None) => Ok(G::S(qubit)),
        ("sdg", None) => Ok(G::Sdg(qubit)),
        ("x", None) => Ok(G::X(qubit)),
        ("y", None) => Ok(G::Y(qubit)),
        ("z", None) => Ok(G::Z(qubit)),
        ("cnot", Some(target)) => Ok(G::Cnot(qubit, target)),
        ("cz", Some(target)) => Ok(G::Cz(qubit, target)),
        ("swap", Some(target)) => Ok(G::Swap(qubit, target)),
        _ => Err(PyValueError::new_err(
            "invalid Clifford gate or target arity",
        )),
    }
}
