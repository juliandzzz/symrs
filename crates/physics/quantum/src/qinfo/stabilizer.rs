//! Exact Pauli algebra and Aaronson–Gottesman tableaux for pure stabilizer states.
//!
//! A string is a global phase times a tensor product of Hermitian Pauli letters.
//! Qubit 0 is the first letter. Gates conjugate observables and tableau rows as
//! `P ↦ U P U†`.

pub use crate::pauli::{
    CliffordGate, MAX_STABILIZER_QUBITS, Pauli, PauliPhase, PauliString, StabilizerError,
};
use crate::pauli::{PauliSymplectic, check_qubit_limit, check_width};

/// Outcome of an ideal projective measurement of a Hermitian Pauli string.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Measurement {
    PlusOne,
    MinusOne,
    /// The two eigenvalues have equal probabilities.
    Random,
}

/// Binary symplectic basis with `n` stabilizers and `n` paired destabilizers.
///
/// The stabilizers are Hermitian commuting generators with eigenvalue `+1`
/// on the represented state. The destabilizer at index `i` anticommutes
/// with stabilizer `i` and commutes with the other stabilizers.
#[derive(Clone, Debug)]
pub struct StabilizerTableau {
    destabilizers: Vec<PauliString>,
    stabilizers: Vec<PauliString>,
}

impl StabilizerTableau {
    /// Creates the computational all-zero state, including the empty register.
    ///
    /// # Errors
    /// Returns [`StabilizerError::QubitLimit`] above [`MAX_STABILIZER_QUBITS`].
    pub fn zero(qubits: usize) -> Result<Self, StabilizerError> {
        check_qubit_limit(qubits)?;
        let mut destabilizers = Vec::with_capacity(qubits);
        let mut stabilizers = Vec::with_capacity(qubits);
        for index in 0..qubits {
            destabilizers.push(PauliSymplectic::on_mask(Pauli::X, 1 << index).positive(qubits));
            stabilizers.push(PauliSymplectic::on_mask(Pauli::Z, 1 << index).positive(qubits));
        }
        Ok(Self {
            destabilizers,
            stabilizers,
        })
    }

    pub fn qubit_count(&self) -> usize {
        self.stabilizers.len()
    }

    /// Returns the current signed stabilizer generators, in paired basis order.
    pub fn stabilizers(&self) -> &[PauliString] {
        &self.stabilizers
    }

    /// Returns the current destabilizer generators, in paired basis order.
    pub fn destabilizers(&self) -> &[PauliString] {
        &self.destabilizers
    }

    /// Evolves the state by one Clifford gate in time linear in the width.
    ///
    /// # Errors
    /// Returns [`StabilizerError::InvalidQubit`] for an out-of-range operand or
    /// [`StabilizerError::RepeatedQubit`] for equal operands of a two-qubit gate.
    /// The tableau is unchanged on error.
    pub fn apply(&mut self, gate: CliffordGate) -> Result<(), StabilizerError> {
        gate.check_operands(self.qubit_count())?;
        for row in self.destabilizers.iter_mut().chain(&mut self.stabilizers) {
            row.conjugate_validated(gate);
        }
        Ok(())
    }

    /// Queries the outcome of measuring `observable` without collapsing the state.
    /// Takes time linear in the width.
    ///
    /// # Errors
    /// Returns [`StabilizerError::WidthMismatch`] or, for an imaginary global
    /// phase, [`StabilizerError::NonHermitianObservable`].
    pub fn measurement(&self, observable: &PauliString) -> Result<Measurement, StabilizerError> {
        check_width(self.qubit_count(), observable.qubit_count())?;
        if !observable.is_hermitian() {
            return Err(StabilizerError::NonHermitianObservable);
        }
        Ok(self.measurement_validated(observable))
    }

    /// Tests equality of the represented pure states up to global phase.
    ///
    /// Generator basis and order need not match; the signs of the stabilizer
    /// groups must match. Different widths are not equivalent. Takes time
    /// quadratic in the width.
    #[must_use]
    pub fn equivalent(&self, other: &Self) -> bool {
        // Both pure-state stabilizer groups have 2^n elements, so one inclusion suffices.
        self.qubit_count() == other.qubit_count()
            && other
                .stabilizers
                .iter()
                .all(|row| self.measurement_validated(row) == Measurement::PlusOne)
    }

    fn measurement_validated(&self, observable: &PauliString) -> Measurement {
        let vector = observable.symplectic();
        if self
            .stabilizers
            .iter()
            .any(|row| row.symplectic().anticommutes(vector))
        {
            return Measurement::Random;
        }
        // In the stabilizer span, pairing with destabilizer i extracts coefficient i.
        let mut representative = PauliSymplectic::IDENTITY.positive(self.qubit_count());
        for (destabilizer, stabilizer) in self.destabilizers.iter().zip(&self.stabilizers) {
            if destabilizer.symplectic().anticommutes(vector) {
                representative = representative.product(stabilizer);
            }
        }
        assert_eq!(
            representative.symplectic(),
            vector,
            "a commuting observable must lie in the unsigned stabilizer span"
        );
        if representative.phase() == observable.phase() {
            Measurement::PlusOne
        } else {
            Measurement::MinusOne
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use CliffordGate as Gate;
    use Measurement::{MinusOne, PlusOne, Random};
    use Pauli::{I, X, Y, Z};
    use PauliPhase as Phase;

    #[test]
    fn pauli_products_and_commutation_match_basis_actions() {
        let operators = two_qubit_paulis();
        for left in &operators {
            for right in &operators {
                let product = left.multiply(right).unwrap();
                let mut commute = true;
                for input in 0..4 {
                    let (middle, right_phase) = pauli_column(right, input);
                    let (output, left_phase) = pauli_column(left, middle);
                    let expected = (output, left_phase * right_phase);
                    assert_eq!(
                        pauli_column(&product, input),
                        expected,
                        "{left:?} * {right:?}"
                    );
                    let (middle, left_phase) = pauli_column(left, input);
                    let (output, right_phase) = pauli_column(right, middle);
                    commute &= expected == (output, right_phase * left_phase);
                }
                assert_eq!(
                    left.commutes_with(right).unwrap(),
                    commute,
                    "{left:?}, {right:?}"
                );
            }
        }
    }

    #[test]
    fn clifford_conjugation_matches_exact_basis_actions_with_all_phases() {
        let gates = [
            Gate::H(0),
            Gate::H(1),
            Gate::S(0),
            Gate::S(1),
            Gate::Sdg(0),
            Gate::Sdg(1),
            Gate::X(0),
            Gate::X(1),
            Gate::Y(0),
            Gate::Y(1),
            Gate::Z(0),
            Gate::Z(1),
            Gate::Cnot(0, 1),
            Gate::Cnot(1, 0),
            Gate::Cz(0, 1),
            Gate::Cz(1, 0),
            Gate::Swap(0, 1),
            Gate::Swap(1, 0),
        ];
        for pauli in two_qubit_paulis() {
            for gate in gates {
                let conjugated = pauli.conjugate(gate).unwrap();
                for input in 0..4 {
                    // U P = P' U avoids dividing out the Hadamard normalization.
                    let (middle, phase) = pauli_column(&pauli, input);
                    let expected = gate_column(gate, middle).map(|value| value * phase);
                    let mut actual = [Gaussian::ZERO; 4];
                    for (middle, value) in gate_column(gate, input).into_iter().enumerate() {
                        let (output, phase) = pauli_column(&conjugated, middle);
                        actual[output] = value * phase;
                    }
                    assert_eq!(actual, expected, "{gate:?} on {pauli:?}, column {input}");
                }
            }
        }
    }

    #[test]
    fn bell_measurements_include_signed_products_and_random_marginals() {
        let bell = state(2, &[Gate::H(0), Gate::Cnot(0, 1)]);
        assert_eq!(bell.measurement(&positive(&[X, X])).unwrap(), PlusOne);
        assert_eq!(bell.measurement(&positive(&[Z, Z])).unwrap(), PlusOne);
        let yy = positive(&[Y, Y]);
        assert_eq!(bell.measurement(&yy).unwrap(), MinusOne);
        let negative_yy = PauliString::new(&[Y, Y], Phase::MinusOne).unwrap();
        assert_eq!(bell.measurement(&negative_yy).unwrap(), PlusOne);
        assert_eq!(bell.measurement(&positive(&[Z, I])).unwrap(), Random);
        assert_eq!(bell.measurement(&positive(&[I, X])).unwrap(), Random);
        assert_eq!(bell.measurement(&yy).unwrap(), MinusOne);
    }

    #[test]
    fn ghz_measurements_recover_non_generating_products_in_the_span() {
        let ghz = state(3, &[Gate::H(0), Gate::Cnot(0, 1), Gate::Cnot(1, 2)]);
        for letters in [[X, X, X], [Z, Z, I], [I, Z, Z], [Z, I, Z]] {
            assert_eq!(ghz.measurement(&positive(&letters)).unwrap(), PlusOne);
        }
        for letters in [[X, Y, Y], [Y, X, Y], [Y, Y, X]] {
            assert_eq!(ghz.measurement(&positive(&letters)).unwrap(), MinusOne);
        }
        for letters in [[Z, Z, Z], [I, I, Z], [X, I, I]] {
            assert_eq!(ghz.measurement(&positive(&letters)).unwrap(), Random);
        }
    }

    #[test]
    fn evolved_tableau_preserves_paired_binary_symplectic_basis() {
        let tableau = state(
            3,
            &[
                Gate::H(0),
                Gate::S(1),
                Gate::Cnot(0, 1),
                Gate::Sdg(0),
                Gate::Y(2),
                Gate::Cz(1, 2),
                Gate::Swap(0, 2),
                Gate::H(1),
            ],
        );
        let stabilizers = tableau.stabilizers();
        let destabilizers = tableau.destabilizers();
        for a in 0..3 {
            assert_eq!(tableau.measurement(&stabilizers[a]).unwrap(), PlusOne);
            assert_eq!(tableau.measurement(&destabilizers[a]).unwrap(), Random);
            for b in 0..3 {
                assert!(stabilizers[a].commutes_with(&stabilizers[b]).unwrap());
                assert!(destabilizers[a].commutes_with(&destabilizers[b]).unwrap());
                assert_eq!(
                    stabilizers[a].commutes_with(&destabilizers[b]).unwrap(),
                    a != b
                );
            }
        }
    }

    #[test]
    fn equivalence_ignores_generator_bases_and_global_phase_but_not_signs() {
        let zero = StabilizerTableau::zero(2).unwrap();
        let different_basis = state(2, &[Gate::Cnot(0, 1), Gate::Swap(0, 1)]);
        assert_ne!(zero.stabilizers(), different_basis.stabilizers());
        assert!(zero.equivalent(&different_basis));
        assert!(different_basis.equivalent(&zero));
        let different_destabilizers = state(2, &[Gate::S(0)]);
        assert_ne!(
            zero.destabilizers(),
            different_destabilizers.destabilizers()
        );
        assert!(zero.equivalent(&different_destabilizers));
        let with_global_phase = state(2, &[Gate::X(0), Gate::Y(0), Gate::Z(0)]);
        assert!(zero.equivalent(&with_global_phase));
        let negative_stabilizer = state(2, &[Gate::X(0)]);
        assert!(!zero.equivalent(&negative_stabilizer));
        assert!(!negative_stabilizer.equivalent(&zero));
        assert!(!zero.equivalent(&state(2, &[Gate::H(0)])));
        assert!(!zero.equivalent(&StabilizerTableau::zero(1).unwrap()));
    }

    #[test]
    fn empty_and_maximum_width_registers_respect_bit_and_sign_boundaries() {
        let empty = StabilizerTableau::zero(0).unwrap();
        assert!(empty.equivalent(&empty));
        assert_eq!(empty.measurement(&positive(&[])).unwrap(), PlusOne);
        assert_eq!(
            empty
                .measurement(&PauliString::new(&[], Phase::MinusOne).unwrap())
                .unwrap(),
            MinusOne
        );
        let last = MAX_STABILIZER_QUBITS - 1;
        let full = state(MAX_STABILIZER_QUBITS, &[Gate::X(last), Gate::Swap(last, 0)]);
        let mut observation = [I; MAX_STABILIZER_QUBITS];
        observation[0] = Z;
        observation[last] = Z;
        let zz = positive(&observation);
        assert_eq!(zz.letters().len(), MAX_STABILIZER_QUBITS);
        assert_eq!(zz.letters().last(), Some(Z));
        assert_eq!(full.measurement(&zz).unwrap(), MinusOne);
    }

    #[test]
    fn invalid_inputs_return_typed_errors_without_mutating_the_state() {
        let too_many = MAX_STABILIZER_QUBITS + 1;
        let size_error = StabilizerError::QubitLimit {
            actual: too_many,
            maximum: MAX_STABILIZER_QUBITS,
        };
        assert_eq!(
            PauliString::new(&[I; MAX_STABILIZER_QUBITS + 1], Phase::PlusOne),
            Err(size_error.clone())
        );
        assert_eq!(PauliString::identity(too_many), Err(size_error.clone()));
        assert_eq!(StabilizerTableau::zero(too_many).unwrap_err(), size_error);
        let mut tableau = StabilizerTableau::zero(2).unwrap();
        let untouched = tableau.clone();
        assert_eq!(
            tableau.apply(Gate::Cnot(0, usize::MAX)),
            Err(StabilizerError::InvalidQubit {
                index: usize::MAX,
                qubits: 2
            })
        );
        assert_eq!(
            tableau.apply(Gate::Swap(1, 1)),
            Err(StabilizerError::RepeatedQubit)
        );
        assert_eq!(
            positive(&[I, I]).conjugate(Gate::Cz(0, 0)),
            Err(StabilizerError::RepeatedQubit)
        );
        assert_eq!(tableau.stabilizers(), untouched.stabilizers());
        assert_eq!(tableau.destabilizers(), untouched.destabilizers());
        let width_error = StabilizerError::WidthMismatch {
            expected: 2,
            actual: 1,
        };
        assert_eq!(
            positive(&[I, I]).multiply(&positive(&[I])),
            Err(width_error.clone())
        );
        assert_eq!(
            positive(&[I, I]).commutes_with(&positive(&[I])),
            Err(width_error.clone())
        );
        assert_eq!(tableau.measurement(&positive(&[I])), Err(width_error));
        for phase in [Phase::PlusI, Phase::MinusI] {
            let imaginary = PauliString::new(&[I, I], phase).unwrap();
            assert_eq!(
                tableau.measurement(&imaginary),
                Err(StabilizerError::NonHermitianObservable)
            );
        }
    }

    fn positive(letters: &[Pauli]) -> PauliString {
        PauliString::new(letters, Phase::PlusOne).unwrap()
    }

    fn state(qubits: usize, gates: &[Gate]) -> StabilizerTableau {
        let mut result = StabilizerTableau::zero(qubits).unwrap();
        for &gate in gates {
            result.apply(gate).unwrap();
        }
        result
    }

    fn two_qubit_paulis() -> Vec<PauliString> {
        let mut paulis = Vec::new();
        for a in [I, X, Y, Z] {
            for b in [I, X, Y, Z] {
                for phase in [Phase::PlusOne, Phase::PlusI, Phase::MinusOne, Phase::MinusI] {
                    let pauli = PauliString::new(&[a, b], phase).unwrap();
                    assert!(pauli.letters().eq([a, b]));
                    assert_eq!(pauli.phase(), phase);
                    paulis.push(pauli);
                }
            }
        }
        paulis
    }

    fn pauli_column(pauli: &PauliString, input: usize) -> (usize, Gaussian) {
        let mut phase = match pauli.phase() {
            Phase::PlusOne => Gaussian(1, 0),
            Phase::PlusI => Gaussian(0, 1),
            Phase::MinusOne => Gaussian(-1, 0),
            Phase::MinusI => Gaussian(0, -1),
        };
        let mut output = input;
        for (q, letter) in pauli.letters().enumerate() {
            let sign = basis_sign(input, q);
            match letter {
                I => {}
                X => output ^= 1 << q,
                Y => {
                    output ^= 1 << q;
                    phase = phase * Gaussian(0, sign);
                }
                Z => phase = phase * Gaussian(sign, 0),
            }
        }
        (output, phase)
    }

    fn gate_column(gate: Gate, input: usize) -> [Gaussian; 4] {
        let mut column = [Gaussian::ZERO; 4];
        let (output, phase) = match gate {
            Gate::H(q) => {
                column[input & !(1 << q)] = Gaussian(1, 0);
                (input | (1 << q), Gaussian(basis_sign(input, q), 0))
            }
            Gate::S(q) => (
                input,
                if input & (1 << q) == 0 {
                    Gaussian(1, 0)
                } else {
                    Gaussian(0, 1)
                },
            ),
            Gate::Sdg(q) => (
                input,
                if input & (1 << q) == 0 {
                    Gaussian(1, 0)
                } else {
                    Gaussian(0, -1)
                },
            ),
            Gate::X(q) => (input ^ (1 << q), Gaussian(1, 0)),
            Gate::Y(q) => (input ^ (1 << q), Gaussian(0, basis_sign(input, q))),
            Gate::Z(q) => (input, Gaussian(basis_sign(input, q), 0)),
            Gate::Cnot(control, target) => {
                (input ^ (((input >> control) & 1) << target), Gaussian(1, 0))
            }
            Gate::Cz(a, b) => (
                input,
                if input == (1 << a) | (1 << b) {
                    Gaussian(-1, 0)
                } else {
                    Gaussian(1, 0)
                },
            ),
            Gate::Swap(a, b) => (
                ((input >> a) & 1) << b | ((input >> b) & 1) << a,
                Gaussian(1, 0),
            ),
        };
        column[output] = phase;
        column
    }

    fn basis_sign(input: usize, q: usize) -> i32 {
        if input & (1 << q) == 0 { 1 } else { -1 }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Gaussian(i32, i32);

    impl Gaussian {
        const ZERO: Self = Self(0, 0);
    }

    impl std::ops::Mul for Gaussian {
        type Output = Self;

        fn mul(self, rhs: Self) -> Self {
            Self(
                self.0 * rhs.0 - self.1 * rhs.1,
                self.0 * rhs.1 + self.1 * rhs.0,
            )
        }
    }
}
