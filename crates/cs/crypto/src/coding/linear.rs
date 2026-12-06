//! Linear block codes in canonical row-space form.

use rayon::prelude::*;
use symrs_algebra::modular::finite_field::PrimeField;
use thiserror::Error;

pub const MAX_LINEAR_CODE_LENGTH: usize = 1024;
pub const MAX_LINEAR_GENERATOR_ROWS: usize = 1024;

/// Maximum number of nonzero codewords a minimum-distance search may inspect.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DistanceBudget {
    max_codewords: u64,
}

impl DistanceBudget {
    #[must_use]
    pub const fn new(max_codewords: u64) -> Self {
        Self { max_codewords }
    }
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum LinearCodeError {
    #[error("code length must be in 1..={MAX_LINEAR_CODE_LENGTH}, got {length}")]
    UnsupportedLength { length: usize },
    #[error("generator has {rows} rows, exceeding the limit of {MAX_LINEAR_GENERATOR_ROWS}")]
    TooManyGeneratorRows { rows: usize },
    #[error("generator row {row} has length {actual}, expected {expected}")]
    GeneratorRowLength {
        row: usize,
        expected: usize,
        actual: usize,
    },
    #[error("generator entry ({row}, {column}) is not a canonical residue modulo {characteristic}")]
    NonCanonicalGeneratorEntry {
        row: usize,
        column: usize,
        characteristic: u64,
    },
    #[error("vector has length {actual}, expected {expected}")]
    VectorLength { expected: usize, actual: usize },
    #[error("vector entry {index} is not a canonical residue modulo {characteristic}")]
    NonCanonicalSymbol { index: usize, characteristic: u64 },
    #[error("minimum distance was not certified within {examined} codewords")]
    DistanceBudgetExceeded { examined: u64 },
}

/// The row space of a generator matrix over a prime field.
///
/// Codes with the same field, length and row space have the same canonical generator.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinearCode {
    field: PrimeField,
    length: usize,
    generator_rref: Vec<Vec<u64>>,
    pivots: Vec<usize>,
}

impl LinearCode {
    /// Constructs the row space of `generator`; dependent and zero rows are discarded.
    /// An empty generator represents the zero code of the specified positive length.
    ///
    /// # Errors
    ///
    /// Returns an error for unsupported sizes, inconsistent row lengths, or entries outside
    /// the canonical residue range `0..p`.
    pub fn from_generator(
        field: PrimeField,
        length: usize,
        generator: &[Vec<u64>],
    ) -> Result<Self, LinearCodeError> {
        if !(1..=MAX_LINEAR_CODE_LENGTH).contains(&length) {
            return Err(LinearCodeError::UnsupportedLength { length });
        }
        if generator.len() > MAX_LINEAR_GENERATOR_ROWS {
            return Err(LinearCodeError::TooManyGeneratorRows {
                rows: generator.len(),
            });
        }
        let characteristic = field.characteristic();
        for (row, entries) in generator.iter().enumerate() {
            if entries.len() != length {
                return Err(LinearCodeError::GeneratorRowLength {
                    row,
                    expected: length,
                    actual: entries.len(),
                });
            }
            if let Some(column) = entries.iter().position(|&x| x >= characteristic) {
                return Err(LinearCodeError::NonCanonicalGeneratorEntry {
                    row,
                    column,
                    characteristic,
                });
            }
        }
        Ok(Self::reduce(field, length, generator.to_vec()))
    }

    #[must_use]
    pub const fn field(&self) -> PrimeField {
        self.field
    }

    #[must_use]
    pub const fn length(&self) -> usize {
        self.length
    }

    #[must_use]
    pub fn dimension(&self) -> usize {
        self.pivots.len()
    }

    /// Returns the canonical generator in reduced row echelon form, with no zero rows.
    #[must_use]
    pub fn generator_rref(&self) -> &[Vec<u64>] {
        &self.generator_rref
    }

    /// Returns the pivot columns of the canonical generator, in ascending order.
    #[must_use]
    pub fn pivot_columns(&self) -> &[usize] {
        &self.pivots
    }

    /// Returns a parity-check matrix with one row per nonpivot column, in ascending order.
    #[must_use]
    pub fn parity_check(&self) -> Vec<Vec<u64>> {
        self.free_columns()
            .map(|column| {
                let mut row = vec![0; self.length];
                row[column] = 1;
                for (&pivot, generator_row) in self.pivots.iter().zip(&self.generator_rref) {
                    row[pivot] = self.field.negate(generator_row[column]);
                }
                row
            })
            .collect()
    }

    /// Returns the orthogonal complement with respect to the standard dot product.
    #[must_use]
    pub fn dual(&self) -> Self {
        Self::reduce(self.field, self.length, self.parity_check())
    }

    /// Encodes canonical message residues as coefficients of the canonical generator rows.
    /// The resulting codeword equals the message on the pivot columns.
    ///
    /// # Errors
    ///
    /// Returns an error for noncanonical entries or a message of the wrong dimension.
    pub fn encode(&self, message: &[u64]) -> Result<Vec<u64>, LinearCodeError> {
        self.validate_vector(message, self.dimension())?;
        let mut word = vec![0; self.length];
        for (&scalar, row) in message
            .iter()
            .zip(&self.generator_rref)
            .filter(|(x, _)| **x != 0)
        {
            for (out, &entry) in word.iter_mut().zip(row) {
                *out = self.field.add(*out, self.field.multiply(scalar, entry));
            }
        }
        Ok(word)
    }

    /// Returns the parity-check matrix times the column vector `word`.
    ///
    /// # Errors
    ///
    /// Returns an error for noncanonical entries or a word of the wrong length.
    pub fn syndrome(&self, word: &[u64]) -> Result<Vec<u64>, LinearCodeError> {
        self.validate_vector(word, self.length)?;
        Ok(self
            .free_columns()
            .map(|column| {
                self.pivots.iter().zip(&self.generator_rref).fold(
                    word[column],
                    |v, (&pivot, row)| {
                        self.field
                            .subtract(v, self.field.multiply(row[column], word[pivot]))
                    },
                )
            })
            .collect())
    }

    /// Returns the least Hamming weight among nonzero codewords, or `None` for the zero code.
    /// Inspects at most the allowed number of codewords and stops early on finding weight one.
    ///
    /// # Errors
    ///
    /// Returns [`LinearCodeError::DistanceBudgetExceeded`] when the budget does not suffice to
    /// certify the exact distance. No approximate distance is returned.
    pub fn minimum_distance(
        &self,
        budget: DistanceBudget,
    ) -> Result<Option<usize>, LinearCodeError> {
        if self.dimension() == 0 {
            return Ok(None);
        }

        let mut message = vec![0; self.dimension()];
        let mut word = vec![0; self.length];
        let last_digit = self.field.characteristic() - 1;
        let mut best = self.length;
        for _ in 0..budget.max_codewords {
            // Advance the message in base p; wrapping a digit to zero adds one modulo p.
            for (digit, row) in message.iter_mut().zip(&self.generator_rref) {
                *digit = self.field.add(*digit, 1);
                for (out, &entry) in word.iter_mut().zip(row) {
                    *out = self.field.add(*out, entry);
                }
                if *digit != 0 {
                    break;
                }
            }
            let weight = word.iter().filter(|&&entry| entry != 0).count();
            assert_ne!(
                weight, 0,
                "a nonzero message in the RREF basis cannot encode zero"
            );
            best = best.min(weight);
            if best == 1 || message.iter().all(|&digit| digit == last_digit) {
                return Ok(Some(best));
            }
        }
        Err(LinearCodeError::DistanceBudgetExceeded {
            examined: budget.max_codewords,
        })
    }

    fn reduce(field: PrimeField, length: usize, mut rows: Vec<Vec<u64>>) -> Self {
        let mut pivots = Vec::new();
        for column in 0..length {
            let rank = pivots.len();
            let Some(pivot_offset) = rows[rank..].iter().position(|row| row[column] != 0) else {
                continue;
            };
            rows.swap(rank, rank + pivot_offset);
            let (before, remaining) = rows.split_at_mut(rank);
            let (pivot, after) = remaining.split_first_mut().expect("pivot row exists");
            let inverse = field.inverse(pivot[column]).expect("pivot is nonzero");
            for entry in &mut pivot[column..] {
                *entry = field.multiply(*entry, inverse);
            }
            let eliminate = |row: &mut Vec<u64>| {
                let scalar = row[column];
                if scalar != 0 {
                    for (entry, &value) in row[column..].iter_mut().zip(&pivot[column..]) {
                        *entry = field.subtract(*entry, field.multiply(scalar, value));
                    }
                }
            };
            if (before.len() + after.len()) * (length - column) >= 32_768 {
                before
                    .par_iter_mut()
                    .chain(after.par_iter_mut())
                    .for_each(eliminate);
            } else {
                before
                    .iter_mut()
                    .chain(after.iter_mut())
                    .for_each(eliminate);
            }
            pivots.push(column);
            if pivots.len() == rows.len() {
                break;
            }
        }
        rows.truncate(pivots.len());
        Self {
            field,
            length,
            generator_rref: rows,
            pivots,
        }
    }

    fn free_columns(&self) -> impl Iterator<Item = usize> + '_ {
        let mut pivots = self.pivots.iter().copied().peekable();
        (0..self.length).filter(move |column| {
            if pivots.peek() == Some(column) {
                pivots.next();
                false
            } else {
                true
            }
        })
    }

    fn validate_vector(&self, vector: &[u64], expected: usize) -> Result<(), LinearCodeError> {
        if vector.len() != expected {
            return Err(LinearCodeError::VectorLength {
                expected,
                actual: vector.len(),
            });
        }
        let characteristic = self.field.characteristic();
        if let Some(index) = vector.iter().position(|&x| x >= characteristic) {
            return Err(LinearCodeError::NonCanonicalSymbol {
                index,
                characteristic,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_generator_and_parity_check_preserve_the_code() {
        let field = PrimeField::new(5).unwrap();
        let generator = [
            vec![0, 0, 0, 0, 0],
            vec![0, 2, 4, 3, 2],
            vec![0, 2, 4, 0, 1],
            vec![0, 0, 0, 3, 1],
        ];
        let code = LinearCode::from_generator(field, 5, &generator).unwrap();
        assert_eq!(code.dimension(), 2);
        assert_eq!(code.pivot_columns(), &[1, 3]);
        assert_eq!(
            code.generator_rref(),
            &[vec![0, 1, 2, 0, 3], vec![0, 0, 0, 1, 2]]
        );
        let checks = [
            vec![1, 0, 0, 0, 0],
            vec![0, 3, 1, 0, 0],
            vec![0, 2, 0, 3, 1],
        ];
        assert_eq!(code.parity_check(), checks);
        let dot = |left: &[u64], right: &[u64]| {
            left.iter()
                .zip(right)
                .fold(0, |sum, (&a, &b)| field.add(sum, field.multiply(a, b)))
        };
        for row in &generator {
            assert!(checks.iter().all(|check| dot(check, row) == 0));
        }
        let word = code.encode(&[2, 4]).unwrap();
        assert_eq!(word, [0, 2, 4, 4, 4]);
        assert_eq!(code.syndrome(&word).unwrap(), [0; 3]);
        let arbitrary = [4, 4, 0, 3, 2];
        assert_eq!(
            code.syndrome(&arbitrary).unwrap(),
            checks.map(|check| dot(&check, &arbitrary))
        );
        let dual = code.dual();
        assert_eq!(dual.dimension(), 3);
        assert_eq!(dual.dual(), code);
        assert_eq!(
            dual,
            LinearCode::from_generator(field, 5, &code.parity_check()).unwrap()
        );
    }

    #[test]
    fn exact_distance_respects_the_number_of_codewords_budgeted() {
        let code = LinearCode::from_generator(
            PrimeField::new(2).unwrap(),
            7,
            &[
                vec![1, 0, 0, 0, 1, 1, 0],
                vec![0, 1, 0, 0, 1, 0, 1],
                vec![0, 0, 1, 0, 0, 1, 1],
                vec![0, 0, 0, 1, 1, 1, 1],
            ],
        )
        .unwrap();
        assert_eq!(
            code.minimum_distance(DistanceBudget::new(14)),
            Err(LinearCodeError::DistanceBudgetExceeded { examined: 14 })
        );
        assert_eq!(code.minimum_distance(DistanceBudget::new(15)), Ok(Some(3)));
        assert_eq!(
            code.dual().minimum_distance(DistanceBudget::new(7)),
            Ok(Some(4))
        );

        let huge = LinearCode::from_generator(
            PrimeField::new(4_294_967_291).unwrap(),
            6,
            &[
                vec![1, 1, 0, 0, 0, 0],
                vec![0, 0, 1, 1, 0, 0],
                vec![0, 0, 0, 0, 1, 1],
            ],
        )
        .unwrap();
        assert_eq!(
            huge.minimum_distance(DistanceBudget::new(0)),
            Err(LinearCodeError::DistanceBudgetExceeded { examined: 0 })
        );
        assert_eq!(
            huge.minimum_distance(DistanceBudget::new(1)),
            Err(LinearCodeError::DistanceBudgetExceeded { examined: 1 })
        );
    }

    #[test]
    fn zero_and_full_spaces_have_complementary_invariants() {
        let field = PrimeField::new(3).unwrap();
        let zero = LinearCode::from_generator(field, 4, &[]).unwrap();
        let full = zero.dual();
        assert_eq!(zero.minimum_distance(DistanceBudget::new(0)), Ok(None));
        assert_eq!(zero.encode(&[]).unwrap(), [0; 4]);
        assert_eq!(zero.syndrome(&[1, 2, 0, 2]).unwrap(), [1, 2, 0, 2]);
        assert_eq!(zero.parity_check(), full.generator_rref());
        assert_eq!(full.dimension(), 4);
        assert!(full.parity_check().is_empty());
        assert_eq!(full.minimum_distance(DistanceBudget::new(1)), Ok(Some(1)));
        assert_eq!(full.dual(), zero);
    }

    #[test]
    fn invalid_matrix_and_word_inputs_are_typed() {
        let field = PrimeField::new(3).unwrap();
        assert_eq!(
            LinearCode::from_generator(field, 0, &[]),
            Err(LinearCodeError::UnsupportedLength { length: 0 })
        );
        let rows = MAX_LINEAR_GENERATOR_ROWS + 1;
        assert_eq!(
            LinearCode::from_generator(field, 1, &vec![vec![0]; rows]),
            Err(LinearCodeError::TooManyGeneratorRows { rows })
        );
        assert_eq!(
            LinearCode::from_generator(field, 2, &[vec![1]]),
            Err(LinearCodeError::GeneratorRowLength {
                row: 0,
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            LinearCode::from_generator(field, 2, &[vec![1, 3]]),
            Err(LinearCodeError::NonCanonicalGeneratorEntry {
                row: 0,
                column: 1,
                characteristic: 3
            })
        );
        let code = LinearCode::from_generator(field, 2, &[vec![1, 2]]).unwrap();
        assert_eq!(
            code.syndrome(&[0]),
            Err(LinearCodeError::VectorLength {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            code.encode(&[3]),
            Err(LinearCodeError::NonCanonicalSymbol {
                index: 0,
                characteristic: 3
            })
        );
    }

    #[test]
    fn parallel_rref_is_canonical_across_thread_counts() {
        let size = 192;
        let field = PrimeField::new(5).unwrap();
        let matrix: Vec<Vec<_>> = (0..size)
            .map(|i| {
                (0..size)
                    .map(|j| {
                        if j < i {
                            0
                        } else if i == j {
                            2
                        } else {
                            u64::try_from((i + j) % 5).unwrap()
                        }
                    })
                    .collect()
            })
            .collect();
        let reduce = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| LinearCode::from_generator(field, size, &matrix).unwrap())
        };
        let serial = reduce(1);
        assert_eq!(serial, reduce(3));
        assert!(serial.parity_check().is_empty());
        for (i, row) in serial.generator_rref().iter().enumerate() {
            assert!(
                row.iter()
                    .enumerate()
                    .all(|(j, &entry)| entry == u64::from(i == j))
            );
        }
    }
}
