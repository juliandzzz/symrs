//! Exact stabilizer and Calderbank–Shor–Steane (CSS) quantum codes.
//!
//! The code space is the common `+1` eigenspace of the supplied Hermitian
//! Pauli operators, including their signs. Logical Paulis are represented by
//! the centralizer modulo the stabilizer group and global Pauli phases.

use std::collections::VecDeque;

use rayon::prelude::{IntoParallelIterator, ParallelIterator};

use thiserror::Error;

use super::stabilizer::{MAX_STABILIZER_QUBITS, Pauli, PauliPhase, PauliString};

/// A validated stabilizer code and its logical Pauli basis.
#[derive(Clone, Debug)]
pub struct StabilizerCode {
    qubits: usize,
    stabilizers: Vec<PauliString>,
    logical_pairs: Vec<LogicalPauliPair>,
}

/// Representatives of an anticommuting logical X and Z on one encoded qubit.
/// Both commute with the stabilizers and with every other pair in their code.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LogicalPauliPair {
    x: PauliString,
    z: PauliString,
}

/// Invalid stabilizer generators or CSS check matrix entries.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum QecError {
    /// The requested width exceeds the Pauli representation limit.
    #[error("{actual} qubits exceed the stabilizer limit of {maximum}")]
    QubitLimit { actual: usize, maximum: usize },
    /// The generator does not act on the specified register width.
    #[error("generator {generator} acts on {actual} qubits, expected {expected}")]
    GeneratorWidth {
        generator: usize,
        expected: usize,
        actual: usize,
    },
    /// The generator has a non-real global phase.
    #[error("generator {generator} is not Hermitian")]
    NonHermitianGenerator { generator: usize },
    /// The generator anticommutes with at least one preceding generator.
    #[error("generator {generator} anticommutes with a preceding generator")]
    AnticommutingGenerator { generator: usize },
    /// The generator and its predecessors generate `-I`.
    #[error("generator {generator} makes the stabilizer group contain -I")]
    NegativeIdentity { generator: usize },
    /// A row of the X- or Z-check matrix has the wrong number of columns.
    #[error("{check:?}-check row {row} has {actual} columns, expected {expected}")]
    CssRowWidth {
        check: Pauli,
        row: usize,
        expected: usize,
        actual: usize,
    },
    /// A CSS check entry is not 0 or 1.
    #[error("{check:?}-check entry ({row}, {column}) is {value}, expected 0 or 1")]
    NonBinaryCssEntry {
        check: Pauli,
        row: usize,
        column: usize,
        value: u8,
    },
}

impl StabilizerCode {
    /// Constructs the common `+1` eigenspace of signed Pauli generators.
    /// Redundant generators, including `+I`, are allowed.
    ///
    /// # Errors
    /// Returns an error if `qubits` exceeds [`MAX_STABILIZER_QUBITS`], a
    /// generator has the wrong width or is not Hermitian, generators
    /// anticommute, or their group contains `-I`.
    pub fn from_stabilizers(qubits: usize, generators: &[PauliString]) -> Result<Self, QecError> {
        check_width_limit(qubits)?;
        let rows = generators.iter().enumerate().map(|(generator, &operator)| {
            if operator.qubit_count() != qubits {
                return Err(QecError::GeneratorWidth {
                    generator,
                    expected: qubits,
                    actual: operator.qubit_count(),
                });
            }
            if !matches!(operator.phase(), PauliPhase::PlusOne | PauliPhase::MinusOne) {
                return Err(QecError::NonHermitianGenerator { generator });
            }
            Ok(StabilizerRow {
                vector: BinaryPauli::from_pauli(&operator),
                operator,
            })
        });
        Self::from_rows(qubits, rows)
    }

    /// Constructs a CSS code from binary X- and Z-check matrices with
    /// `qubits` columns, using one positive Pauli generator per row.
    /// Empty matrices, zero rows, and redundant rows are allowed.
    ///
    /// # Errors
    /// Returns an error if `qubits` exceeds [`MAX_STABILIZER_QUBITS`], a row
    /// has the wrong width or a non-binary entry, or `H_X H_Z^T` is nonzero
    /// over GF(2). Commutation errors index the X rows followed by the Z rows.
    pub fn from_css(
        qubits: usize,
        x_checks: &[&[u8]],
        z_checks: &[&[u8]],
    ) -> Result<Self, QecError> {
        check_width_limit(qubits)?;
        let rows = [(Pauli::X, x_checks), (Pauli::Z, z_checks)]
            .into_iter()
            .flat_map(|(check, rows)| {
                rows.iter()
                    .enumerate()
                    .map(move |(row, entries)| css_row(qubits, check, row, entries))
            });
        Self::from_rows(qubits, rows)
    }

    /// Number of physical qubits.
    pub fn qubit_count(&self) -> usize {
        self.qubits
    }

    /// Number of encoded qubits, equal to the register width minus the stabilizer rank.
    pub fn logical_qubit_count(&self) -> usize {
        self.logical_pairs.len()
    }

    /// An independent signed generator basis, not necessarily a subset of the input.
    pub fn stabilizers(&self) -> &[PauliString] {
        &self.stabilizers
    }

    /// Deterministic canonical commutation pairs for the logical Pauli space.
    /// The representatives have positive phases, are not necessarily minimum
    /// weight, and are pure X and pure Z, respectively, for a CSS code.
    pub fn logical_pairs(&self) -> &[LogicalPauliPair] {
        &self.logical_pairs
    }

    /// Exact minimum Pauli weight in the centralizer outside the stabilizer
    /// group, ignoring global phases. Returns `None` when no qubits are encoded.
    ///
    /// This searches in increasing weight and takes exponential time in the
    /// worst case. Construction does not run the search.
    pub fn distance(&self) -> Option<usize> {
        if self.logical_pairs.is_empty() {
            return None;
        }
        let checks = self.stabilizers.iter().chain(
            self.logical_pairs
                .iter()
                .flat_map(|pair| [pair.x(), pair.z()]),
        );
        let syndromes = single_qubit_syndromes(self.qubits, checks);
        let stabilizer_mask = (1_u128 << self.stabilizers.len()) - 1;
        let distance = (1..=self.qubits)
            .find(|&weight| has_outer_coset_at_weight(&syndromes, weight, stabilizer_mask))
            .expect("a nonzero logical space contains a nontrivial logical Pauli");
        Some(distance)
    }

    fn from_rows(
        qubits: usize,
        rows: impl IntoIterator<Item = Result<StabilizerRow, QecError>>,
    ) -> Result<Self, QecError> {
        let mut basis = Vec::new();
        for (index, row) in rows.into_iter().enumerate() {
            insert_stabilizer(&mut basis, row?, index)?;
        }
        let logical_pairs = logical_pairs(qubits, &basis);
        Ok(Self {
            qubits,
            stabilizers: basis.into_iter().map(|row| row.operator).collect(),
            logical_pairs,
        })
    }
}

impl LogicalPauliPair {
    /// Physical Pauli representative of the encoded X operator.
    pub fn x(&self) -> &PauliString {
        &self.x
    }

    /// Physical Pauli representative of the encoded Z operator.
    pub fn z(&self) -> &PauliString {
        &self.z
    }
}

fn check_width_limit(qubits: usize) -> Result<(), QecError> {
    if qubits > MAX_STABILIZER_QUBITS {
        return Err(QecError::QubitLimit {
            actual: qubits,
            maximum: MAX_STABILIZER_QUBITS,
        });
    }
    Ok(())
}

fn css_row(
    qubits: usize,
    check: Pauli,
    row: usize,
    entries: &[u8],
) -> Result<StabilizerRow, QecError> {
    if entries.len() != qubits {
        return Err(QecError::CssRowWidth {
            check,
            row,
            expected: qubits,
            actual: entries.len(),
        });
    }
    let offset = match check {
        Pauli::X => 0,
        Pauli::Z => Z_OFFSET,
        _ => unreachable!("CSS checks are X or Z"),
    };
    let mut support = 0;
    for (column, &value) in entries.iter().enumerate() {
        match value {
            0 => (),
            1 => support |= 1_u128 << column,
            _ => {
                return Err(QecError::NonBinaryCssEntry {
                    check,
                    row,
                    column,
                    value,
                });
            }
        }
    }
    let vector = BinaryPauli(support << offset);
    Ok(StabilizerRow {
        vector,
        operator: vector.positive_pauli(qubits),
    })
}

struct StabilizerRow {
    vector: BinaryPauli,
    operator: PauliString,
}

fn insert_stabilizer(
    basis: &mut Vec<StabilizerRow>,
    mut row: StabilizerRow,
    generator: usize,
) -> Result<(), QecError> {
    for pivot in basis.iter() {
        // Adding a stabilizer does not change the remaining commutation tests.
        if row.vector.anticommutes(pivot.vector) {
            return Err(QecError::AnticommutingGenerator { generator });
        }
        if row.vector.0 & pivot.vector.pivot_bit() != 0 {
            row.vector.0 ^= pivot.vector.0;
            row.operator = row
                .operator
                .multiply(&pivot.operator)
                .expect("validated widths match");
        }
    }
    if row.vector.0 == 0 {
        return if row.operator.phase() == PauliPhase::PlusOne {
            Ok(())
        } else {
            Err(QecError::NegativeIdentity { generator })
        };
    }
    let pivot_bit = row.vector.pivot_bit();
    let index = basis.partition_point(|entry| entry.vector.pivot_bit() < pivot_bit);
    basis.insert(index, row);
    Ok(())
}

fn logical_pairs(qubits: usize, stabilizers: &[StabilizerRow]) -> Vec<LogicalPauliPair> {
    let mut centralizer = centralizer_basis(qubits, stabilizers);
    let logical_count = qubits - stabilizers.len();
    let mut pairs = Vec::with_capacity(logical_count);
    while let Some(x) = centralizer.pop_front() {
        let Some(partner) = centralizer.iter().position(|&z| x.anticommutes(z)) else {
            // The radical of the centralizer is the stabilizer space itself.
            continue;
        };
        let z = centralizer
            .remove(partner)
            .expect("the partner index exists");
        for row in &mut centralizer {
            let with_x = row.anticommutes(x);
            let with_z = row.anticommutes(z);
            if with_x {
                row.0 ^= z.0;
            }
            if with_z {
                row.0 ^= x.0;
            }
        }
        pairs.push(LogicalPauliPair {
            x: x.positive_pauli(qubits),
            z: z.positive_pauli(qubits),
        });
    }
    assert_eq!(
        pairs.len(),
        logical_count,
        "wrong dimension of the Pauli quotient"
    );
    pairs
}

fn centralizer_basis(qubits: usize, stabilizers: &[StabilizerRow]) -> VecDeque<BinaryPauli> {
    let pivots = stabilizers
        .iter()
        .fold(0, |mask, row| mask | row.vector.pivot_bit());
    // Solve the dot-product nullspace in echelon order, then swap X and Z
    // coordinates to obtain the symplectic orthogonal complement.
    (Z_OFFSET..Z_OFFSET + qubits)
        .chain(0..qubits)
        .map(|column| 1_u128 << column)
        .filter(|bit| pivots & bit == 0)
        .map(|mut vector| {
            for row in stabilizers.iter().rev() {
                if odd_parity(vector & row.vector.0) {
                    vector ^= row.vector.pivot_bit();
                }
            }
            BinaryPauli(vector).swap_xz()
        })
        .collect()
}

fn single_qubit_syndromes<'a>(
    qubits: usize,
    checks: impl IntoIterator<Item = &'a PauliString>,
) -> Vec<[u128; 3]> {
    let mut syndromes = vec![[0; 3]; qubits];
    for (index, check) in checks.into_iter().enumerate() {
        let bit = 1_u128 << index;
        for (letter, syndrome) in check.letters().zip(&mut syndromes) {
            let x = if matches!(letter, Pauli::Y | Pauli::Z) {
                bit
            } else {
                0
            };
            let z = if matches!(letter, Pauli::X | Pauli::Y) {
                bit
            } else {
                0
            };
            syndrome[0] |= x;
            syndrome[1] |= z;
            syndrome[2] |= x ^ z;
        }
    }
    syndromes
}

fn has_outer_coset_at_weight(
    syndromes: &[[u128; 3]],
    weight: usize,
    stabilizer_mask: u128,
) -> bool {
    let mut positions = 0..=syndromes.len() - weight;
    let search = |qubit| search_with_site(syndromes, qubit, weight, 0, stabilizer_mask);
    // Split expensive weight layers by their first occupied site.
    if syndromes.len() >= 16 && weight >= 4 {
        positions.into_par_iter().any(search)
    } else {
        positions.any(search)
    }
}

fn has_outer_coset(
    syndromes: &[[u128; 3]],
    weight: usize,
    parity: u128,
    stabilizer_mask: u128,
) -> bool {
    if weight == 0 {
        // A centralizer element is nontrivial iff it pairs with a logical basis element.
        return parity & stabilizer_mask == 0 && parity != 0;
    }
    (0..=syndromes.len() - weight)
        .any(|qubit| search_with_site(syndromes, qubit, weight, parity, stabilizer_mask))
}

fn search_with_site(
    syndromes: &[[u128; 3]],
    qubit: usize,
    weight: usize,
    parity: u128,
    stabilizer_mask: u128,
) -> bool {
    syndromes[qubit].iter().any(|&single| {
        has_outer_coset(
            &syndromes[qubit + 1..],
            weight - 1,
            parity ^ single,
            stabilizer_mask,
        )
    })
}

const Z_OFFSET: usize = u64::BITS as usize;

/// X support in the low word and Z support in the high word.
#[derive(Clone, Copy)]
struct BinaryPauli(u128);

impl BinaryPauli {
    fn from_pauli(operator: &PauliString) -> Self {
        let mut vector = 0;
        for (index, letter) in operator.letters().enumerate() {
            if matches!(letter, Pauli::X | Pauli::Y) {
                vector |= 1_u128 << index;
            }
            if matches!(letter, Pauli::Y | Pauli::Z) {
                vector |= 1_u128 << (index + Z_OFFSET);
            }
        }
        Self(vector)
    }

    fn positive_pauli(self, qubits: usize) -> PauliString {
        let mut letters = [Pauli::I; MAX_STABILIZER_QUBITS];
        let letters = &mut letters[..qubits];
        for (index, letter) in letters.iter_mut().enumerate() {
            let x = self.0 & (1_u128 << index) != 0;
            let z = self.0 & (1_u128 << (index + Z_OFFSET)) != 0;
            *letter = match (x, z) {
                (false, false) => Pauli::I,
                (true, false) => Pauli::X,
                (true, true) => Pauli::Y,
                (false, true) => Pauli::Z,
            };
        }
        PauliString::new(letters, PauliPhase::PlusOne).expect("validated Pauli width")
    }

    fn anticommutes(self, other: Self) -> bool {
        odd_parity(self.0 & other.swap_xz().0)
    }

    fn swap_xz(self) -> Self {
        Self(self.0.rotate_left(u64::BITS))
    }

    fn pivot_bit(self) -> u128 {
        1_u128 << self.0.trailing_zeros()
    }
}

fn odd_parity(value: u128) -> bool {
    value.count_ones() & 1 != 0
}

#[cfg(test)]
mod tests;
