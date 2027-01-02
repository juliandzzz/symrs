//! Packed Pauli algebra shared by fermion encodings, tableaux, and codes.

use thiserror::Error;

/// Maximum width of a Pauli string or tableau: one packed word per binary mask.
pub const MAX_STABILIZER_QUBITS: usize = u64::BITS as usize;

/// A Hermitian single-qubit Pauli letter, with no global phase.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Pauli {
    I,
    X,
    Y,
    Z,
}

/// The four scalar phases of a Pauli operator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PauliPhase {
    PlusOne = 0,
    PlusI = 1,
    MinusOne = 2,
    MinusI = 3,
}

/// A phased tensor product of Pauli letters on a fixed number of qubits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PauliString {
    qubits: usize,
    vector: PauliSymplectic,
    phase: PauliPhase,
}

/// Clifford gates with zero-based operand indices.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CliffordGate {
    H(usize),
    /// The phase gate `diag(1, i)`.
    S(usize),
    /// The inverse phase gate `diag(1, -i)`.
    Sdg(usize),
    X(usize),
    Y(usize),
    Z(usize),
    /// Controlled NOT, with operands `(control, target)`.
    Cnot(usize, usize),
    Cz(usize, usize),
    Swap(usize, usize),
}

/// Invalid operand or unsupported width in an exact stabilizer operation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum StabilizerError {
    #[error("{actual} qubits exceed the stabilizer limit of {maximum}")]
    QubitLimit { actual: usize, maximum: usize },
    #[error("qubit {index} is outside a {qubits}-qubit register")]
    InvalidQubit { index: usize, qubits: usize },
    #[error("a two-qubit Clifford gate requires distinct qubits")]
    RepeatedQubit,
    #[error("expected {expected} qubits, got {actual}")]
    WidthMismatch { expected: usize, actual: usize },
    #[error("a Pauli measurement requires a real global phase")]
    NonHermitianObservable,
}

impl PauliString {
    /// Creates a Pauli string with qubit 0 at the first letter.
    ///
    /// # Errors
    /// Returns [`StabilizerError::QubitLimit`] above [`MAX_STABILIZER_QUBITS`].
    pub fn new(letters: &[Pauli], phase: PauliPhase) -> Result<Self, StabilizerError> {
        let qubits = letters.len();
        check_qubit_limit(qubits)?;
        let mut vector = PauliSymplectic::IDENTITY;
        for (index, &letter) in letters.iter().enumerate() {
            vector = vector ^ PauliSymplectic::on_mask(letter, 1 << index);
        }
        Ok(Self {
            qubits,
            vector,
            phase,
        })
    }

    /// Creates the identity on the given number of qubits.
    ///
    /// # Errors
    /// Returns [`StabilizerError::QubitLimit`] above [`MAX_STABILIZER_QUBITS`].
    pub fn identity(qubits: usize) -> Result<Self, StabilizerError> {
        check_qubit_limit(qubits)?;
        Ok(PauliSymplectic::IDENTITY.positive(qubits))
    }

    pub fn qubit_count(&self) -> usize {
        self.qubits
    }

    pub fn phase(&self) -> PauliPhase {
        self.phase
    }

    /// Iterates over the Hermitian letters in increasing qubit index.
    pub fn letters(&self) -> impl ExactSizeIterator<Item = Pauli> + '_ {
        (0..self.qubits).map(|index| self.vector.letter(index))
    }

    /// Returns the ordered operator product `self * rhs`.
    ///
    /// # Errors
    /// Returns [`StabilizerError::WidthMismatch`] if the widths differ.
    pub fn multiply(&self, rhs: &Self) -> Result<Self, StabilizerError> {
        check_width(self.qubits, rhs.qubits)?;
        Ok(self.product(rhs))
    }

    /// Tests commutation, independent of global phases.
    ///
    /// # Errors
    /// Returns [`StabilizerError::WidthMismatch`] if the widths differ.
    pub fn commutes_with(&self, rhs: &Self) -> Result<bool, StabilizerError> {
        check_width(self.qubits, rhs.qubits)?;
        Ok(!self.vector.anticommutes(rhs.vector))
    }

    /// Returns `U self U†` for the supplied Clifford gate.
    ///
    /// # Errors
    /// Returns [`StabilizerError::InvalidQubit`] for an out-of-range operand or
    /// [`StabilizerError::RepeatedQubit`] for equal operands of a two-qubit gate.
    pub fn conjugate(&self, gate: CliffordGate) -> Result<Self, StabilizerError> {
        gate.check_operands(self.qubits)?;
        let mut result = *self;
        result.conjugate_validated(gate);
        Ok(result)
    }

    pub(crate) fn symplectic(&self) -> PauliSymplectic {
        self.vector
    }

    pub(crate) fn is_hermitian(&self) -> bool {
        matches!(self.phase, PauliPhase::PlusOne | PauliPhase::MinusOne)
    }

    pub(crate) fn product(&self, rhs: &Self) -> Self {
        let (vector, negative) = self.vector.ordered_product(rhs.vector);
        // Each Hermitian Y contributes iXZ before the product, and XZ = -iY after it.
        let power = self.phase as i32
            + rhs.phase as i32
            + self.vector.y_count()
            + rhs.vector.y_count()
            + 2 * i32::from(negative)
            - vector.y_count();
        Self {
            qubits: self.qubits,
            vector,
            phase: PauliPhase::from_power_of_i(power),
        }
    }

    pub(crate) fn conjugate_validated(&mut self, gate: CliffordGate) {
        if self.vector.conjugate(gate) {
            self.phase = PauliPhase::from_power_of_i(self.phase as i32 + 2);
        }
    }
}

/// Phase-free binary coordinates. Lexicographic (x, z) order fixes sparse term order.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct PauliSymplectic {
    x: u64,
    z: u64,
}

impl PauliSymplectic {
    pub(crate) const IDENTITY: Self = Self { x: 0, z: 0 };

    pub(crate) fn from_masks(x: u64, z: u64) -> Self {
        Self { x, z }
    }

    pub(crate) fn on_mask(letter: Pauli, mask: u64) -> Self {
        match letter {
            Pauli::I => Self::IDENTITY,
            Pauli::X => Self::from_masks(mask, 0),
            Pauli::Y => Self::from_masks(mask, mask),
            Pauli::Z => Self::from_masks(0, mask),
        }
    }

    pub(crate) fn positive(self, qubits: usize) -> PauliString {
        PauliString {
            qubits,
            vector: self,
            phase: PauliPhase::PlusOne,
        }
    }

    pub(crate) fn ordered_xz(self, qubits: usize) -> PauliString {
        PauliString {
            qubits,
            vector: self,
            phase: PauliPhase::from_power_of_i(-self.y_count()),
        }
    }

    /// Multiply X(x)Z(z) words, returning whether crossing Z through X negates the coefficient.
    pub(crate) fn ordered_product(self, rhs: Self) -> (Self, bool) {
        (self ^ rhs, (self.z & rhs.x).count_ones() & 1 != 0)
    }

    pub(crate) fn anticommutes(self, rhs: Self) -> bool {
        ((self.x & rhs.z) ^ (self.z & rhs.x)).count_ones() & 1 != 0
    }

    /// The one-site operator testing the first nonzero coordinate (X columns before Z).
    /// Its (x, z) order is exactly the pivot order: Z bits first, then X bits.
    pub(crate) fn dual_pivot(self) -> Self {
        if self.x != 0 {
            Self::from_masks(0, self.x.isolate_lowest_one())
        } else {
            Self::from_masks(self.z.isolate_lowest_one(), 0)
        }
    }

    pub(crate) fn support(self) -> impl Iterator<Item = (usize, Pauli)> {
        let mut remaining = self.x | self.z;
        std::iter::from_fn(move || {
            if remaining == 0 {
                return None;
            }
            let index = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            Some((index, self.letter(index)))
        })
    }

    fn letter(self, index: usize) -> Pauli {
        let bit = 1 << index;
        match (self.x & bit != 0, self.z & bit != 0) {
            (false, false) => Pauli::I,
            (true, false) => Pauli::X,
            (true, true) => Pauli::Y,
            (false, true) => Pauli::Z,
        }
    }

    fn y_count(self) -> i32 {
        (self.x & self.z).count_ones() as i32
    }

    /// Conjugate Hermitian letters in place and return the sign flip.
    fn conjugate(&mut self, gate: CliffordGate) -> bool {
        match gate {
            CliffordGate::H(q) => self.hadamard(1 << q),
            CliffordGate::S(q) => {
                let x = self.x & (1 << q);
                let negate = x & self.z != 0;
                self.z ^= x;
                negate
            }
            CliffordGate::Sdg(q) => {
                let x = self.x & (1 << q);
                let negate = x & !self.z != 0;
                self.z ^= x;
                negate
            }
            CliffordGate::X(q) => self.z & (1 << q) != 0,
            CliffordGate::Y(q) => (self.x ^ self.z) & (1 << q) != 0,
            CliffordGate::Z(q) => self.x & (1 << q) != 0,
            CliffordGate::Cnot(control, target) => self.cnot(1 << control, 1 << target),
            CliffordGate::Cz(control, target) => {
                let target = 1 << target;
                let before = self.hadamard(target);
                let middle = self.cnot(1 << control, target);
                before ^ middle ^ self.hadamard(target)
            }
            CliffordGate::Swap(a, b) => {
                self.x = swap_bits(self.x, 1 << a, 1 << b);
                self.z = swap_bits(self.z, 1 << a, 1 << b);
                false
            }
        }
    }

    fn hadamard(&mut self, bit: u64) -> bool {
        let negate = self.x & self.z & bit != 0;
        let difference = (self.x ^ self.z) & bit;
        self.x ^= difference;
        self.z ^= difference;
        negate
    }

    fn cnot(&mut self, control: u64, target: u64) -> bool {
        let x_control = self.x & control != 0;
        let z_target = self.z & target != 0;
        let x_target = self.x & target != 0;
        let z_control = self.z & control != 0;
        // In the Hermitian-letter convention the sign flips iff x_c z_t (x_t XOR z_c XOR 1).
        let negate = x_control && z_target && (x_target == z_control);
        if x_control {
            self.x ^= target;
        }
        if z_target {
            self.z ^= control;
        }
        negate
    }
}

impl std::ops::BitXor for PauliSymplectic {
    type Output = Self;

    fn bitxor(self, rhs: Self) -> Self {
        Self::from_masks(self.x ^ rhs.x, self.z ^ rhs.z)
    }
}

impl CliffordGate {
    pub(crate) fn check_operands(self, qubits: usize) -> Result<(), StabilizerError> {
        let (first, second) = match self {
            Self::H(q) | Self::S(q) | Self::Sdg(q) | Self::X(q) | Self::Y(q) | Self::Z(q) => {
                (q, None)
            }
            Self::Cnot(a, b) | Self::Cz(a, b) | Self::Swap(a, b) => (a, Some(b)),
        };
        if let Some(index) = [Some(first), second]
            .into_iter()
            .flatten()
            .find(|&q| q >= qubits)
        {
            return Err(StabilizerError::InvalidQubit { index, qubits });
        }
        if second == Some(first) {
            return Err(StabilizerError::RepeatedQubit);
        }
        Ok(())
    }
}

impl PauliPhase {
    fn from_power_of_i(power: i32) -> Self {
        [Self::PlusOne, Self::PlusI, Self::MinusOne, Self::MinusI][power.rem_euclid(4) as usize]
    }
}

pub(crate) fn check_width(expected: usize, actual: usize) -> Result<(), StabilizerError> {
    if expected != actual {
        return Err(StabilizerError::WidthMismatch { expected, actual });
    }
    Ok(())
}

pub(crate) fn check_qubit_limit(actual: usize) -> Result<(), StabilizerError> {
    if actual > MAX_STABILIZER_QUBITS {
        return Err(StabilizerError::QubitLimit {
            actual,
            maximum: MAX_STABILIZER_QUBITS,
        });
    }
    Ok(())
}

fn swap_bits(word: u64, a: u64, b: u64) -> u64 {
    if (word & a != 0) != (word & b != 0) {
        word ^ (a | b)
    } else {
        word
    }
}
