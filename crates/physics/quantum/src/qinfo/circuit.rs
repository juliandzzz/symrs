//! Bounded exact simulation and analytic differentiation of parameterized circuits.

use symrs::math::{DifferentiationError, SymbolicMatrixError};
use symrs::simplification::{complex_im, complex_re};
use symrs::{SymbolicExprMatrix, differentiate};
use symrs_core::{
    BudgetExceeded, DomainCondition, ExactConstant, Expr, ExprView, Symbol, WorkGuard,
};
use thiserror::Error;

use super::spectrum::{Amplitude, AngleError, Phase};

const MAX_WIRES: usize = 64;
const MAX_GATES: usize = 4096;
const MAX_DENSE_QUBITS: usize = 6;
const MAX_WORK: usize = 1_000_000;

/// Gate operands use little-endian qubit indices. Angle expressions denote real radians.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Gate {
    Rx(usize, Expr),
    Ry(usize, Expr),
    Rz(usize, Expr),
    Phase(usize, Expr),
    H(usize),
    X(usize),
    Y(usize),
    Z(usize),
    Cnot(usize, usize),
    Cz(usize, usize),
    CRz(usize, usize, Expr),
}

/// A time-ordered sequence: the first inserted gate acts first.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Circuit {
    qubits: usize,
    gates: Vec<Gate>,
    global_phase: Phase,
    conditions: Vec<DomainCondition>,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum CircuitError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("{actual} qubits exceed the circuit limit of {maximum}")]
    QubitLimit { actual: usize, maximum: usize },
    #[error("qubit {index} is outside a {qubits}-qubit circuit")]
    InvalidQubit { index: usize, qubits: usize },
    #[error("a controlled gate requires distinct qubits")]
    RepeatedQubit,
    #[error("at most {MAX_GATES} gates can be appended")]
    GateLimit,
    #[error("the exact amplitude arithmetic exhausted its work budget")]
    WorkLimit,
    #[error("observable must have shape {dimension} by {dimension}")]
    ObservableShape { dimension: usize },
    #[error("parameter-shift requires an observable independent of the differentiated parameter")]
    ParameterDependentObservable,
    #[error(transparent)]
    Angle(#[from] AngleError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
}

impl Circuit {
    /// Creates an empty circuit on up to 64 wires.
    pub fn new(qubits: usize) -> Result<Self, CircuitError> {
        check_size(qubits, MAX_WIRES)?;
        Ok(Self {
            qubits,
            gates: Vec::new(),
            global_phase: Phase::default(),
            conditions: Vec::new(),
        })
    }

    pub fn qubit_count(&self) -> usize {
        self.qubits
    }

    /// Multiplies the entire circuit by exp(i angle), for a real angle in radians.
    pub fn add_global_phase(&mut self, angle: Expr) -> Result<(), CircuitError> {
        Phase::check_input(&angle)?;
        self.global_phase = self
            .global_phase
            .added(&Phase::from_expr(&angle))
            .modulo_pi_multiple(2);
        self.conditions.extend_from_slice(angle.domain_conditions());
        Ok(())
    }

    pub fn gates(&self) -> impl ExactSizeIterator<Item = &Gate> {
        self.gates.iter()
    }

    pub fn push(&mut self, gate: Gate) -> Result<(), CircuitError> {
        if self.gates.len() == MAX_GATES {
            return Err(CircuitError::GateLimit);
        }
        let support = gate.support();
        if let Some(index) = support
            .into_iter()
            .flatten()
            .find(|&index| index >= self.qubits)
        {
            return Err(CircuitError::InvalidQubit {
                index,
                qubits: self.qubits,
            });
        }
        if support[0].is_some() && support[0] == support[1] {
            return Err(CircuitError::RepeatedQubit);
        }
        if let Some(angle) = gate.angle() {
            Phase::check_input(angle)?;
            self.conditions.extend_from_slice(angle.domain_conditions());
        }
        self.gates.push(gate);
        Ok(())
    }

    /// Cancels involutions and merges like rotations across proven commuting gates.
    /// Periods distinguish SU(2) rotations (4π) from phase gates (2π).
    pub fn simplified(&self) -> Self {
        let mut simplified = Self {
            qubits: self.qubits,
            gates: Vec::with_capacity(self.gates.len()),
            global_phase: self.global_phase.clone(),
            conditions: self.conditions.clone(),
        };
        for gate in &self.gates {
            simplified.append_simplified(gate.clone());
        }
        simplified
    }

    /// Returns the exact output from the computational all-zero input.
    pub fn statevector(&self) -> Result<Vec<Expr>, CircuitError> {
        let dimension = self.dense_dimension()?;
        let mut work = WorkGuard::with_limit(Some(MAX_WORK));
        let state = self.run_with_phase(dimension, 0, &mut work)?;
        Ok(state
            .iter()
            .map(|value| self.guard(value.to_expr()))
            .collect())
    }

    /// Returns the unitary with output basis states indexing rows and inputs indexing columns.
    pub fn unitary(&self) -> Result<SymbolicExprMatrix, CircuitError> {
        let dimension = self.dense_dimension()?;
        let mut work = WorkGuard::with_limit(Some(MAX_WORK));
        let mut entries = Vec::new();
        for column in 0..dimension {
            for (row, value) in self
                .run_with_phase(dimension, column, &mut work)?
                .into_iter()
                .enumerate()
            {
                if !value.is_zero() || !self.conditions.is_empty() {
                    entries.push((row, column, self.guard(value.to_expr())));
                }
            }
        }
        Ok(SymbolicExprMatrix::from_triplets(
            dimension, dimension, entries,
        )?)
    }

    /// Evaluates ⟨0|U† O U|0⟩ exactly, without requiring the operator to be Hermitian.
    pub fn expectation(&self, observable: &SymbolicExprMatrix) -> Result<Expr, CircuitError> {
        let dimension = self.dense_dimension()?;
        let observable = Observable::new(observable, dimension)?;
        let mut work = WorkGuard::with_limit(Some(MAX_WORK));
        let state = EvaluatedState::new(self.run(dimension, 0, None, &mut work)?);
        let value = observable.contract(|row, col| state.coefficient(row, col, &mut work))?;
        Ok(self.guard(value))
    }

    /// Differentiates each gate occurrence via exact shifted runs and the angle chain rule.
    /// Controlled Rz has two positive gaps, 1/2 and 1, so it uses four shifts.
    pub fn parameter_shift_gradient(
        &self,
        observable: &SymbolicExprMatrix,
        variable: &Symbol,
    ) -> Result<Expr, CircuitError> {
        let dimension = self.dense_dimension()?;
        if observable
            .iter_stored()
            .any(|(_, _, expr)| expr.contains_symbol(variable))
        {
            return Err(CircuitError::ParameterDependentObservable);
        }
        let observable = Observable::new(observable, dimension)?;
        let mut work = WorkGuard::with_limit(Some(MAX_WORK));
        let mut terms = Vec::new();
        for (index, gate) in self.gates.iter().enumerate() {
            let Some(angle) = gate.angle() else { continue };
            if !angle.contains_symbol(variable) {
                continue;
            }
            let derivative = differentiate(angle, variable)?;
            if derivative == Expr::integer(0) {
                continue;
            }
            let shifted = self.shifted_states(index, dimension, &mut work)?;
            let difference = observable.contract(|row, col| {
                let mut value = Amplitude::default();
                for (weight, state) in &shifted {
                    value.add_product(
                        weight,
                        &state.coefficient(row, col, &mut work)?,
                        &mut work,
                    )?;
                }
                Ok(value)
            })?;
            terms.extend(scale_terms(derivative, &difference));
        }
        Ok(self.guard(observable.guard(Expr::add(terms))))
    }

    /// The exact real global phase with all circuit parameter domain conditions.
    pub fn global_phase_expression(&self) -> Expr {
        self.guard(self.global_phase.to_expr())
    }

    fn run_with_phase(
        &self,
        dimension: usize,
        basis: usize,
        work: &mut WorkGuard,
    ) -> Result<Vec<Amplitude>, BudgetExceeded> {
        let mut state = self.run(dimension, basis, None, work)?;
        if !self.global_phase.is_zero() {
            let phase = Amplitude::cis(self.global_phase.clone());
            for amplitude in &mut state {
                *amplitude = amplitude.product(&phase, work)?;
            }
        }
        Ok(state)
    }

    fn guard(&self, value: Expr) -> Expr {
        value.with_conditions(self.conditions.iter().cloned())
    }

    fn shifted_states(
        &self,
        index: usize,
        dimension: usize,
        work: &mut WorkGuard,
    ) -> Result<Vec<(Amplitude, EvaluatedState)>, CircuitError> {
        let mut rules = vec![(2, Amplitude::real(1).scaled(1, 2))];
        if matches!(self.gates[index], Gate::CRz(..)) {
            let mut coefficient = Amplitude::real(1);
            coefficient.add(&Amplitude::sqrt_two_power(1).scaled(-1, 1));
            rules.push((1, coefficient.scaled(1, 4)));
        }
        let mut result = Vec::with_capacity(2 * rules.len());
        for (denominator, weight) in rules {
            for sign in [1, -1] {
                let shift = Phase::pi(sign, denominator);
                let state = self.run(dimension, 0, Some((index, &shift)), work)?;
                result.push((weight.scaled(sign, 1), EvaluatedState::new(state)));
            }
        }
        Ok(result)
    }

    fn dense_dimension(&self) -> Result<usize, CircuitError> {
        check_size(self.qubits, MAX_DENSE_QUBITS)?;
        Ok(1 << self.qubits)
    }

    fn run(
        &self,
        dimension: usize,
        basis: usize,
        shift: Option<(usize, &Phase)>,
        work: &mut WorkGuard,
    ) -> Result<Vec<Amplitude>, BudgetExceeded> {
        let mut state = vec![Amplitude::default(); dimension];
        state[basis] = Amplitude::real(1);
        for (index, gate) in self.gates.iter().enumerate() {
            work.charge(dimension)?;
            let displacement = shift.filter(|(at, _)| *at == index).map(|(_, shift)| shift);
            Kernel::from_gate(gate, displacement).apply(&mut state, work)?;
        }
        Ok(state)
    }

    fn append_simplified(&mut self, mut gate: Gate) {
        if let Some(angle) = gate.angle() {
            let phase = Phase::from_expr(angle).modulo_pi_multiple(gate.period());
            if phase.is_zero() {
                return;
            }
            gate = gate.with_angle(phase.to_expr());
        }
        let mut cursor = self.gates.len();
        while cursor > 0 {
            cursor -= 1;
            let previous = &self.gates[cursor];
            if previous.angle().is_none() && equivalent_involution(previous, &gate) {
                self.gates.remove(cursor);
                return;
            }
            if let Some(fused) = previous.fused_angle(&gate) {
                self.gates.remove(cursor);
                if fused.is_zero() {
                    return;
                }
                gate = gate.with_angle(fused.to_expr());
                continue;
            }
            if !previous.commutes_with(&gate) {
                break;
            }
        }
        self.gates.push(gate);
    }
}

impl Gate {
    fn support(&self) -> [Option<usize>; 2] {
        match self {
            Self::Cnot(a, b) | Self::Cz(a, b) | Self::CRz(a, b, _) => [Some(*a), Some(*b)],
            Self::H(a)
            | Self::X(a)
            | Self::Y(a)
            | Self::Z(a)
            | Self::Rx(a, _)
            | Self::Ry(a, _)
            | Self::Rz(a, _)
            | Self::Phase(a, _) => [Some(*a), None],
        }
    }

    fn angle(&self) -> Option<&Expr> {
        match self {
            Self::Rx(_, angle)
            | Self::Ry(_, angle)
            | Self::Rz(_, angle)
            | Self::Phase(_, angle)
            | Self::CRz(_, _, angle) => Some(angle),
            _ => None,
        }
    }

    fn with_angle(&self, angle: Expr) -> Self {
        match *self {
            Self::Rx(q, _) => Self::Rx(q, angle),
            Self::Ry(q, _) => Self::Ry(q, angle),
            Self::Rz(q, _) => Self::Rz(q, angle),
            Self::Phase(q, _) => Self::Phase(q, angle),
            Self::CRz(c, q, _) => Self::CRz(c, q, angle),
            _ => unreachable!("only angle gates can have their angle replaced"),
        }
    }

    fn period(&self) -> i32 {
        if matches!(self, Self::Phase(..)) {
            2
        } else {
            4
        }
    }

    fn fused_angle(&self, rhs: &Self) -> Option<Phase> {
        if std::mem::discriminant(self) != std::mem::discriminant(rhs)
            || self.support() != rhs.support()
        {
            return None;
        }
        Some(
            Phase::from_expr(self.angle()?)
                .added(&Phase::from_expr(rhs.angle()?))
                .modulo_pi_multiple(self.period()),
        )
    }

    fn diagonal(&self) -> bool {
        matches!(
            self,
            Self::Z(_) | Self::Phase(..) | Self::Rz(..) | Self::Cz(..) | Self::CRz(..)
        )
    }

    fn commutes_with(&self, rhs: &Self) -> bool {
        use Gate::*;
        if (self.diagonal() && rhs.diagonal())
            || self
                .support()
                .into_iter()
                .flatten()
                .all(|q| !rhs.support().contains(&Some(q)))
        {
            return true;
        }
        match (self, rhs) {
            (Cnot(a, b), Cnot(c, d)) => a != d && b != c,
            (Cnot(control, target), other) | (other, Cnot(control, target)) => match other {
                Z(q) | Phase(q, _) | Rz(q, _) => q == control,
                X(q) | Rx(q, _) => q == target,
                _ => false,
            },
            (X(a) | Rx(a, _), X(b) | Rx(b, _)) | (Y(a) | Ry(a, _), Y(b) | Ry(b, _)) => a == b,
            _ => false,
        }
    }
}

fn equivalent_involution(lhs: &Gate, rhs: &Gate) -> bool {
    lhs == rhs || matches!((lhs,rhs), (Gate::Cz(a,b), Gate::Cz(c,d)) if a == d && b == c)
}

struct Kernel {
    target: usize,
    control: Option<usize>,
    entries: [[Amplitude; 2]; 2],
}

impl Kernel {
    fn from_gate(gate: &Gate, shift: Option<&Phase>) -> Self {
        let [first, second] = gate.support();
        let first = first.expect("each gate acts on at least one wire");
        let (target, control) = second.map_or((first, None), |q| (q, Some(first)));
        let phase = |angle| {
            let phase = Phase::from_expr(angle);
            shift.map_or_else(|| phase.clone(), |shift| phase.added(shift))
        };
        let zero = Amplitude::default;
        let one = || Amplitude::real(1);
        let entries = match gate {
            Gate::X(_) | Gate::Cnot(..) => [[zero(), one()], [one(), zero()]],
            Gate::Z(_) | Gate::Cz(..) => [[one(), zero()], [zero(), Amplitude::real(-1)]],
            Gate::Y(_) => [
                [zero(), Amplitude::cis(Phase::pi(-1, 2))],
                [Amplitude::cis(Phase::pi(1, 2)), zero()],
            ],
            Gate::H(_) => {
                let h = Amplitude::sqrt_two_power(-1);
                [[h.clone(), h.clone()], [h.clone(), h.scaled(-1, 1)]]
            }
            Gate::Phase(_, angle) => [[one(), zero()], [zero(), Amplitude::cis(phase(angle))]],
            Gate::Rz(_, angle) | Gate::CRz(_, _, angle) => {
                let p = Amplitude::cis(phase(angle).scaled(1, 2));
                [[p.conjugate(), zero()], [zero(), p]]
            }
            Gate::Rx(_, angle) | Gate::Ry(_, angle) => {
                let phase = phase(angle).scaled(1, 2);
                let p = Amplitude::cis(phase.clone()).scaled(1, 2);
                let n = p.conjugate();
                let mut cosine = p.clone();
                cosine.add(&n);
                if matches!(gate, Gate::Rx(..)) {
                    let mut minus_i_sine = n;
                    minus_i_sine.add(&p.scaled(-1, 1));
                    [
                        [cosine.clone(), minus_i_sine.clone()],
                        [minus_i_sine, cosine],
                    ]
                } else {
                    let mut sine = Amplitude::cis(phase.added(&Phase::pi(-1, 2))).scaled(1, 2);
                    sine.add(&sine.conjugate());
                    [[cosine.clone(), sine.scaled(-1, 1)], [sine, cosine]]
                }
            }
        };
        Self {
            target,
            control,
            entries,
        }
    }

    fn apply(&self, state: &mut [Amplitude], work: &mut WorkGuard) -> Result<(), BudgetExceeded> {
        let mask = 1 << self.target;
        for low in 0..state.len() {
            if low & mask != 0 || self.control.is_some_and(|q| low & (1 << q) == 0) {
                continue;
            }
            let high = low | mask;
            let mut pair = [Amplitude::default(), Amplitude::default()];
            for (output, entries) in pair.iter_mut().zip(&self.entries) {
                output.add_product(&entries[0], &state[low], work)?;
                output.add_product(&entries[1], &state[high], work)?;
            }
            [state[low], state[high]] = pair;
        }
        Ok(())
    }
}

struct EvaluatedState {
    state: Vec<Amplitude>,
    conjugate: Vec<Amplitude>,
}

impl EvaluatedState {
    fn new(state: Vec<Amplitude>) -> Self {
        let conjugate = state.iter().map(Amplitude::conjugate).collect();
        Self { state, conjugate }
    }

    fn coefficient(
        &self,
        row: usize,
        col: usize,
        work: &mut WorkGuard,
    ) -> Result<Amplitude, BudgetExceeded> {
        self.conjugate[row].product(&self.state[col], work)
    }
}

struct Observable {
    terms: Vec<(usize, usize, Expr, Expr)>,
    conditions: Vec<DomainCondition>,
}

impl Observable {
    fn new(observable: &SymbolicExprMatrix, dimension: usize) -> Result<Self, CircuitError> {
        if observable.shape() != (dimension, dimension) {
            return Err(CircuitError::ObservableShape { dimension });
        }
        let terms = observable
            .iter_stored()
            .map(|(i, j, m)| (i, j, complex_re(m, None), complex_im(m, None)))
            .collect();
        Ok(Self {
            terms,
            conditions: observable.domain_conditions().to_vec(),
        })
    }

    fn guard(&self, value: Expr) -> Expr {
        value.with_conditions(self.conditions.iter().cloned())
    }

    fn contract(
        &self,
        mut element: impl FnMut(usize, usize) -> Result<Amplitude, BudgetExceeded>,
    ) -> Result<Expr, BudgetExceeded> {
        let mut real = Vec::new();
        let mut imaginary = Vec::new();
        for (row, col, a, b) in &self.terms {
            let (c, d) = element(*row, *col)?.parts();
            real.extend(scale_terms(a.clone(), &c));
            real.extend(scale_terms(Expr::mul([Expr::integer(-1), b.clone()]), &d));
            imaginary.extend(scale_terms(a.clone(), &d));
            imaginary.extend(scale_terms(b.clone(), &c));
        }
        Ok(Expr::add([
            Expr::add(real),
            Expr::mul([
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
                Expr::add(imaginary),
            ]),
        ])
        .with_conditions(self.conditions.iter().cloned()))
    }
}

fn scale_terms(scale: Expr, value: &Expr) -> impl Iterator<Item = Expr> + '_ {
    let terms = match value.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(value),
    };
    terms.iter().map(move |term| {
        Expr::mul([scale.clone(), term.clone()])
            .with_conditions(value.domain_conditions().iter().cloned())
    })
}

fn check_size(actual: usize, maximum: usize) -> Result<(), CircuitError> {
    if actual > maximum {
        return Err(CircuitError::QubitLimit { actual, maximum });
    }
    Ok(())
}

impl From<BudgetExceeded> for CircuitError {
    fn from(error: BudgetExceeded) -> Self {
        match error {
            BudgetExceeded::Cancelled(reason) => Self::Cancelled(reason),
            BudgetExceeded::Exhausted { .. } | BudgetExceeded::Overflow => Self::WorkLimit,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn circuit(qubits: usize, gates: impl IntoIterator<Item = Gate>) -> Circuit {
        let mut circuit = Circuit::new(qubits).unwrap();
        for gate in gates {
            circuit.push(gate).unwrap();
        }
        circuit
    }

    fn operator(dimension: usize, entries: &[(usize, usize, i32)]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_triplets(
            dimension,
            dimension,
            entries.iter().map(|&(i, j, v)| (i, j, Expr::integer(v))),
        )
        .unwrap()
    }

    #[test]
    fn repeated_parameters_use_occurrence_shifts_and_chain_rule() {
        let theta = Expr::symbol("theta");
        let angle = Expr::mul([Expr::integer(2), theta.clone()]);
        let circuit = circuit(
            2,
            [
                Gate::Ry(0, theta.clone()),
                Gate::Cnot(0, 1),
                Gate::Cnot(0, 1),
                Gate::Ry(0, angle),
            ],
        );
        let z = operator(4, &[(0, 0, 1), (1, 1, -1), (2, 2, 1), (3, 3, -1)]);
        let value = circuit.expectation(&z).unwrap();
        assert_eq!(
            value,
            Expr::apply("cos", [Expr::mul([Expr::integer(3), theta.clone()])])
        );
        let variable = theta.as_symbol().unwrap();
        assert_eq!(
            circuit.parameter_shift_gradient(&z, variable).unwrap(),
            differentiate(&value, variable).unwrap()
        );
    }

    #[test]
    fn controlled_rotation_resolves_both_spectral_gaps() {
        let theta = Expr::symbol("theta");
        let circuit = circuit(2, [Gate::H(0), Gate::H(1), Gate::CRz(0, 1, theta.clone())]);
        let operator = operator(4, &[(0, 1, 1), (1, 0, 1), (1, 3, 1), (3, 1, 1)]);
        let variable = theta.as_symbol().unwrap();
        let value = circuit.expectation(&operator).unwrap();
        assert_eq!(
            circuit
                .parameter_shift_gradient(&operator, variable)
                .unwrap(),
            differentiate(&value, variable).unwrap()
        );
        assert_ne!(value, Expr::apply("cos", [theta]));
    }

    #[test]
    fn commuting_cancellation_and_rotation_periods_preserve_global_phase() {
        let theta = Expr::symbol("theta");
        let original = circuit(
            2,
            [
                Gate::Cnot(0, 1),
                Gate::Rz(0, theta.clone()),
                Gate::Cnot(0, 1),
                Gate::Rz(0, Expr::mul([Expr::integer(-1), theta])),
                Gate::Rx(1, Phase::pi(2, 1).to_expr()),
                Gate::Phase(1, Phase::pi(2, 1).to_expr()),
            ],
        );
        let reduced = original.simplified();
        assert_eq!(reduced.gates().len(), 1);
        assert_eq!(original.unitary().unwrap(), reduced.unitary().unwrap());
        assert_eq!(
            reduced.statevector().unwrap(),
            [
                Expr::integer(-1),
                Expr::integer(0),
                Expr::integer(0),
                Expr::integer(0)
            ]
        );
    }

    #[test]
    fn validates_operands_and_separates_dense_limit_from_builder_limit() {
        let mut wide = Circuit::new(7).unwrap();
        assert_eq!(
            wide.statevector(),
            Err(CircuitError::QubitLimit {
                actual: 7,
                maximum: 6
            })
        );
        assert_eq!(wide.push(Gate::Cz(1, 1)), Err(CircuitError::RepeatedQubit));
        assert_eq!(
            wide.push(Gate::Y(7)),
            Err(CircuitError::InvalidQubit {
                index: 7,
                qubits: 7
            })
        );
    }

    #[test]
    fn complex_observable_and_global_phase_have_exact_gradients() {
        let theta = Expr::symbol("theta");
        let mut circuit = circuit(1, [Gate::Rx(0, theta.clone())]);
        circuit
            .add_global_phase(Expr::apply("sin", [theta.clone()]))
            .unwrap();
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let y = SymbolicExprMatrix::from_triplets(
            2,
            2,
            [
                (0, 1, Expr::mul([Expr::integer(-1), i.clone()])),
                (1, 0, i.clone()),
            ],
        )
        .unwrap();
        let value = circuit.expectation(&y).unwrap();
        assert_eq!(
            value,
            Expr::mul([Expr::integer(-1), Expr::apply("sin", [theta.clone()])])
        );
        let variable = theta.as_symbol().unwrap();
        assert_eq!(
            circuit.parameter_shift_gradient(&y, variable).unwrap(),
            differentiate(&value, variable).unwrap()
        );
        assert_eq!(
            circuit.push(Gate::Rz(0, i)),
            Err(CircuitError::Angle(AngleError::NonReal))
        );
    }
}
