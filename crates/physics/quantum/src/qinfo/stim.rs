//! Stim text export for Clifford circuits and stabilizer-code memory experiments.

use std::fmt::Write as _;

use symrs_core::Expr;
use thiserror::Error;

use super::circuit::{Circuit, Gate};
use super::qec::{LogicalPauliPair, StabilizerCode};
use super::spectrum::Phase;
use crate::pauli::{Pauli, PauliPhase, PauliString};

/// The logical operators measured in a Stim memory experiment.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LogicalBasis {
    X,
    #[default]
    Z,
}

/// The circuit cannot be represented using the supported Stim Clifford gates.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum StimError {
    /// A rotation is outside the Clifford subset or is not provably in it.
    #[error("gate {gate_index} ({gate}) needs an exact Clifford angle for Stim export")]
    NonClifford {
        gate_index: usize,
        gate: &'static str,
    },
    /// Stim cannot preserve preconditions attached to the global phase.
    #[error("Stim export cannot preserve circuit domain conditions")]
    DomainConditions,
}

impl Circuit {
    /// Exports a Clifford circuit as Stim text, up to unobservable global phase.
    ///
    /// Single-qubit rotations require exact multiples of π/2 and controlled
    /// Rz requires exact multiples of π. An idle register retains its width.
    pub fn to_stim(&self) -> Result<String, StimError> {
        let mut program = CliffordText::default();
        for (index, gate) in self.gates().enumerate() {
            program
                .append(gate)
                .map_err(|gate| StimError::NonClifford {
                    gate_index: index,
                    gate,
                })?;
        }
        if !self
            .global_phase_expression()
            .domain_conditions()
            .is_empty()
        {
            return Err(StimError::DomainConditions);
        }
        if program.width < self.qubit_count() {
            program.gate("I", &[self.qubit_count() - 1]);
        }
        Ok(program.text)
    }
}

impl StabilizerCode {
    /// Exports a two-round Stim memory experiment in the logical Z basis.
    pub fn to_stim(&self) -> String {
        self.to_stim_with_basis(LogicalBasis::Z)
    }

    /// Exports a noiseless memory experiment with signed Pauli measurements.
    ///
    /// The first round projects the register onto a joint eigenstate of all
    /// checks and the chosen logical operators. The second round detects
    /// changes in the checks (`DETECTOR`) and logical values
    /// (`OBSERVABLE_INCLUDE`). Insert a noise model between the rounds at
    /// `TICK`. Both logical bases cannot be measured in the same experiment
    /// because each logical X/Z pair anticommutes.
    pub fn to_stim_with_basis(&self, basis: LogicalBasis) -> String {
        if self.qubit_count() == 0 {
            return String::new();
        }
        let logical = match basis {
            LogicalBasis::X => LogicalPauliPair::x,
            LogicalBasis::Z => LogicalPauliPair::z,
        };
        let checks = self.stabilizers();
        let operators = || {
            checks
                .iter()
                .chain(self.logical_pairs().iter().map(logical))
        };
        let mut text = String::from("R");
        for wire in 0..self.qubit_count() {
            write!(text, " {wire}").expect("writing to String cannot fail");
        }
        text.push('\n');
        for operator in operators() {
            append_measurement(&mut text, operator);
        }
        text.push_str("TICK\n");
        let previous = checks.len() + self.logical_qubit_count() + 1;
        for (index, operator) in operators().enumerate() {
            append_measurement(&mut text, operator);
            if index < checks.len() {
                writeln!(text, "DETECTOR rec[-1] rec[-{previous}]")
                    .expect("writing to String cannot fail");
            } else {
                let id = index - checks.len();
                writeln!(text, "OBSERVABLE_INCLUDE({id}) rec[-1] rec[-{previous}]")
                    .expect("writing to String cannot fail");
            }
        }
        text
    }
}

#[derive(Default)]
struct CliffordText {
    text: String,
    width: usize,
}

impl CliffordText {
    fn append(&mut self, gate: &Gate) -> Result<(), &'static str> {
        match gate {
            Gate::H(q) => self.gate("H", &[*q]),
            Gate::X(q) => self.gate("X", &[*q]),
            Gate::Y(q) => self.gate("Y", &[*q]),
            Gate::Z(q) => self.gate("Z", &[*q]),
            Gate::Cnot(c, t) => self.gate("CX", &[*c, *t]),
            Gate::Cz(c, t) => self.gate("CZ", &[*c, *t]),
            Gate::Rx(q, angle) => {
                self.rotate(*q, angle, ["SQRT_X", "X", "SQRT_X_DAG"])
                    .ok_or("rx")?;
            }
            Gate::Ry(q, angle) => {
                self.rotate(*q, angle, ["SQRT_Y", "Y", "SQRT_Y_DAG"])
                    .ok_or("ry")?;
            }
            Gate::Rz(q, angle) | Gate::Phase(q, angle) => {
                let name = if matches!(gate, Gate::Rz(..)) {
                    "rz"
                } else {
                    "phase"
                };
                self.rotate(*q, angle, ["S", "Z", "S_DAG"]).ok_or(name)?;
            }
            Gate::CRz(c, t, angle) => {
                // CRz(θ) = P(-θ/2) on the control followed by controlled P(θ).
                let turns = clifford_power(angle, 1).ok_or("crz")?;
                if let Some(name) = [None, Some("S_DAG"), Some("Z"), Some("S")][turns] {
                    self.gate(name, &[*c]);
                }
                if turns % 2 == 1 {
                    self.gate("CZ", &[*c, *t]);
                }
            }
        }
        Ok(())
    }

    fn rotate(&mut self, qubit: usize, angle: &Expr, names: [&str; 3]) -> Option<()> {
        if let Some(index) = clifford_power(angle, 2)?.checked_sub(1) {
            self.gate(names[index], &[qubit]);
        }
        Some(())
    }

    fn gate(&mut self, name: &str, qubits: &[usize]) {
        self.text.push_str(name);
        for &qubit in qubits {
            write!(self.text, " {qubit}").expect("writing to String cannot fail");
            self.width = self.width.max(qubit + 1);
        }
        self.text.push('\n');
    }
}

fn clifford_power(angle: &Expr, denominator: i32) -> Option<usize> {
    if !angle.domain_conditions().is_empty() {
        return None;
    }
    let phase = Phase::from_expr(angle).modulo_pi_multiple(4 / denominator);
    (0..4).position(|k| phase == Phase::pi(k, denominator))
}

fn append_measurement(text: &mut String, operator: &PauliString) {
    let mut support = operator.symplectic().support().peekable();
    let (first, pauli) = support
        .next()
        .expect("code checks and logicals are not identity");
    let sign = if operator.phase() == PauliPhase::MinusOne {
        "!"
    } else {
        ""
    };
    if pauli == Pauli::Z && support.peek().is_none() {
        writeln!(text, "M {sign}{first}").expect("writing to String cannot fail");
        return;
    }
    write!(text, "MPP {sign}{}{first}", pauli_letter(pauli))
        .expect("writing to String cannot fail");
    for (wire, pauli) in support {
        write!(text, "*{}{wire}", pauli_letter(pauli)).expect("writing to String cannot fail");
    }
    text.push('\n');
}

fn pauli_letter(pauli: Pauli) -> char {
    match pauli {
        Pauli::X => 'X',
        Pauli::Y => 'Y',
        Pauli::Z => 'Z',
        Pauli::I => unreachable!("identity factors are not measurement targets"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::DomainCondition;

    #[test]
    fn rejects_a_domain_condition_even_on_a_zero_global_phase() {
        let mut circuit = Circuit::new(0).unwrap();
        let guarded_zero =
            Expr::integer(0).with_domain_condition(DomainCondition::NonZero(Expr::symbol("theta")));
        circuit.add_global_phase(guarded_zero).unwrap();
        assert_eq!(circuit.to_stim(), Err(StimError::DomainConditions));
    }

    #[test]
    fn exact_clifford_rotations_and_idle_wires() {
        let phase = |n, d| Phase::pi(n, d).to_expr();
        let mut circuit = Circuit::new(4).unwrap();
        for gate in [
            Gate::H(0),
            Gate::Phase(0, phase(1, 2)),
            Gate::Cnot(0, 1),
            Gate::Cz(1, 0),
            Gate::Rx(0, phase(-1, 2)),
            Gate::Ry(1, phase(1, 2)),
            Gate::Rz(1, phase(3, 1)),
            Gate::CRz(0, 1, phase(1, 1)),
            Gate::CRz(1, 2, phase(2, 1)),
        ] {
            circuit.push(gate).unwrap();
        }
        circuit.add_global_phase(phase(1, 4)).unwrap();
        assert_eq!(
            circuit.to_stim().unwrap(),
            "H 0\nS 0\nCX 0 1\nCZ 1 0\nSQRT_X_DAG 0\nSQRT_Y 1\nZ 1\nS_DAG 0\nCZ 0 1\nZ 1\nI 3\n"
        );
        circuit.push(Gate::Phase(1, phase(1, 4))).unwrap();
        assert_eq!(
            circuit.to_stim(),
            Err(StimError::NonClifford {
                gate_index: 9,
                gate: "phase"
            })
        );
    }

    #[test]
    fn row_reduction_exports_one_minus_sign_across_sparse_high_bits() {
        let [xx, yy] = [Pauli::X, Pauli::Y].map(|letter| {
            let mut letters = [Pauli::I; 64];
            letters[0] = letter;
            letters[63] = letter;
            PauliString::new(&letters, PauliPhase::PlusOne).unwrap()
        });
        let code = StabilizerCode::from_stabilizers(64, &[xx, yy]).unwrap();
        let text = code.to_stim();
        assert_eq!(text.matches("MPP X0*X63\n").count(), 2);
        assert_eq!(text.matches("MPP !Z0*Z63\n").count(), 2);
    }

    #[test]
    fn signed_and_non_diagonal_checks_produce_record_parities() {
        let checks = [
            PauliString::new(&[Pauli::I, Pauli::I, Pauli::Z], PauliPhase::MinusOne).unwrap(),
            PauliString::new(&[Pauli::X, Pauli::Y, Pauli::I], PauliPhase::PlusOne).unwrap(),
        ];
        let code = StabilizerCode::from_stabilizers(3, &checks).unwrap();
        let z = code.to_stim();
        let x = code.to_stim_with_basis(LogicalBasis::X);
        assert_ne!(x, z);
        for text in [z, x] {
            assert!(text.starts_with("R 0 1 2\n"));
            assert_eq!(text.matches("M !2\n").count(), 2);
            assert_eq!(text.matches("MPP X0*Y1\n").count(), 2);
            assert_eq!(text.matches("DETECTOR rec[-1] rec[-4]\n").count(), 2);
            assert_eq!(
                text.matches("OBSERVABLE_INCLUDE(0) rec[-1] rec[-4]\n")
                    .count(),
                1
            );
        }
    }
}
