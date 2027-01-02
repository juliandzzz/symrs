//! Exact NPA moment matrices for bipartite, dichotomic measurements.
//!
//! Rows are operator words and each entry is the moment of the reduced
//! product of the adjoint of its row word with its column word. Solve the
//! resulting relaxation with [`super::sdp::solve_npa_bound`].

use std::collections::{BTreeMap, btree_map::Entry};

use symrs::SymbolicExprMatrix;
use symrs::math::SymbolicMatrixError;
use symrs_core::{ExactConstant, Expr};
use thiserror::Error;

pub use certificate::{tsirelson_bound, verify_tsirelson_sos};

/// Maximum number of settings supported for each party.
pub const MAX_NPA_SETTINGS_PER_PARTY: usize = 32;
/// Maximum number of matrix rows, checked before allocating.
pub const MAX_NPA_DIMENSION: usize = 256;
/// Maximum number of letters accepted when constructing a moment word.
pub const MAX_NPA_WORD_LENGTH: usize = 4;

/// A Hermitian, ±1-valued observable, with a zero-based setting index.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Observable {
    /// Alice’s observable.
    Alice(usize),
    /// Bob’s observable.
    Bob(usize),
}

/// NPA relaxation in the ±1 observable basis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NpaLevel {
    /// Identity and single observables.
    One,
    /// Level one with all Alice–Bob pairs.
    OnePlusAb,
    /// All reduced words of length at most two.
    Two,
}

/// A canonical word modulo involutions and inter-party commutation.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct NpaWord {
    alice: Vec<usize>,
    bob: Vec<usize>,
}

/// An exact normalized moment matrix, with repeated entries sharing moment indices.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NpaMatrix {
    basis: Vec<NpaWord>,
    moments: Vec<NpaWord>,
    entries: Vec<usize>,
}

/// Invalid scenarios and resource-limit violations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum NpaError {
    /// A party has no settings, or exceeds the supported number.
    #[error(
        "each party needs 1..={MAX_NPA_SETTINGS_PER_PARTY} settings (got Alice {alice}, Bob {bob})"
    )]
    SettingCount { alice: usize, bob: usize },
    /// The word contains a setting index outside the global limit.
    #[error("setting index is out of range: {0:?}")]
    SettingIndex(Observable),
    /// The requested word is longer than any supported moment.
    #[error("NPA word has {0} letters, exceeding the limit of {MAX_NPA_WORD_LENGTH}")]
    WordLength(usize),
    /// The requested matrix exceeds the dense storage limit.
    #[error("NPA dimension {0} exceeds the limit of {MAX_NPA_DIMENSION}")]
    Dimension(usize),
    /// The variable name prefix has too many bytes.
    #[error("NPA moment variable prefixes may contain at most 128 bytes")]
    MomentPrefixLength,
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

impl NpaWord {
    /// Reduces a word, retaining the relative order of each party’s operators.
    ///
    /// # Errors
    /// Rejects words and setting indices outside the global NPA limits.
    pub fn new(letters: &[Observable]) -> Result<Self, NpaError> {
        if letters.len() > MAX_NPA_WORD_LENGTH {
            return Err(NpaError::WordLength(letters.len()));
        }
        for &letter in letters {
            let (Observable::Alice(setting) | Observable::Bob(setting)) = letter;
            if setting >= MAX_NPA_SETTINGS_PER_PARTY {
                return Err(NpaError::SettingIndex(letter));
            }
        }
        Ok(Self::reduce(letters.iter().copied()))
    }

    /// The multiplicative identity; its expectation is fixed to one.
    pub fn identity() -> Self {
        Self {
            alice: Vec::new(),
            bob: Vec::new(),
        }
    }

    /// Returns letters in canonical order (Alice first, then Bob).
    pub fn observables(&self) -> impl Iterator<Item = Observable> + '_ {
        self.alice
            .iter()
            .copied()
            .map(Observable::Alice)
            .chain(self.bob.iter().copied().map(Observable::Bob))
    }

    /// Reverses each party’s word; the moment of this word is the conjugate moment.
    pub fn adjoint(&self) -> Self {
        Self {
            alice: self.alice.iter().rev().copied().collect(),
            bob: self.bob.iter().rev().copied().collect(),
        }
    }

    /// Multiplies two canonical words up to the supported reduced word length.
    pub fn multiply(&self, rhs: &Self) -> Result<Self, NpaError> {
        let result = self.product(rhs);
        let length = result.alice.len() + result.bob.len();
        if length > MAX_NPA_WORD_LENGTH {
            return Err(NpaError::WordLength(length));
        }
        Ok(result)
    }

    fn reduce(letters: impl IntoIterator<Item = Observable>) -> Self {
        let mut word = Self::identity();
        for observable in letters {
            let (party, setting) = match observable {
                Observable::Alice(setting) => (&mut word.alice, setting),
                Observable::Bob(setting) => (&mut word.bob, setting),
            };
            if party.last() == Some(&setting) {
                party.pop();
            } else {
                party.push(setting);
            }
        }
        word
    }

    fn product(&self, rhs: &Self) -> Self {
        Self::reduce(self.observables().chain(rhs.observables()))
    }
}

impl NpaMatrix {
    /// Builds a moment matrix for the CHSH scenario (two settings per party).
    pub fn for_chsh(level: NpaLevel) -> Result<Self, NpaError> {
        Self::new(level, 2, 2)
    }

    /// Builds the normalized moment matrix for the chosen level and settings.
    ///
    /// # Errors
    /// Rejects invalid setting counts and matrices above [`MAX_NPA_DIMENSION`].
    pub fn new(
        level: NpaLevel,
        alice_settings: usize,
        bob_settings: usize,
    ) -> Result<Self, NpaError> {
        let dimension = matrix_dimension(level, alice_settings, bob_settings)?;
        let basis = row_basis(level, alice_settings, bob_settings, dimension);
        let mut moments = Vec::new();
        let mut indices = BTreeMap::new();
        let mut entries = Vec::with_capacity(dimension * dimension);
        for row in &basis {
            let adjoint = row.adjoint();
            for column in &basis {
                let word = adjoint.product(column);
                let index = match indices.entry(word) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let index = moments.len();
                        moments.push(entry.key().clone());
                        entry.insert(index);
                        index
                    }
                };
                entries.push(index);
            }
        }
        Ok(Self {
            basis,
            moments,
            entries,
        })
    }

    /// The ordered list of row and column operator words.
    pub fn basis(&self) -> &[NpaWord] {
        &self.basis
    }

    /// Finds the matrix coordinate of a basis word.
    pub fn basis_index(&self, word: &NpaWord) -> Option<usize> {
        self.basis.iter().position(|candidate| candidate == word)
    }

    /// The number of rows and columns.
    pub fn dimension(&self) -> usize {
        self.basis.len()
    }

    /// Unique moment words in index order; index zero is the identity moment.
    pub fn moment_words(&self) -> &[NpaWord] {
        &self.moments
    }

    /// Looks up a moment index by coordinates in the matrix basis.
    pub fn entry_moment_index(&self, row: usize, column: usize) -> Option<usize> {
        let dimension = self.dimension();
        (row < dimension && column < dimension).then(|| self.entries[row * dimension + column])
    }

    /// The canonical moment word at the given matrix coordinates.
    pub fn entry(&self, row: usize, column: usize) -> Option<&NpaWord> {
        self.entry_moment_index(row, column)
            .map(|index| &self.moments[index])
    }
}

/// The CHSH Bell functional in canonical moment order: `A₀B₀ + A₀B₁ + A₁B₀ − A₁B₁`.
pub fn chsh_terms() -> [(NpaWord, i8); 4] {
    [(0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, -1)].map(|(x, y, c)| {
        (
            NpaWord::reduce([Observable::Alice(x), Observable::Bob(y)]),
            c,
        )
    })
}

/// Coefficients of α⟨A₀⟩ + CHSH. For |α| ≤ 2 the quantum maximum is √(8 + 2α²).
pub fn tilted_chsh_terms(tilt: f64) -> [(NpaWord, f64); 5] {
    let [a, b, c, d] = chsh_terms().map(|(word, coefficient)| (word, f64::from(coefficient)));
    [a, b, c, d, (NpaWord::reduce([Observable::Alice(0)]), tilt)]
}

/// The Collins–Gisin I3322 inequality with local bound zero. It uses
/// outcome +1 probabilities P(Aₓ=+1), P(Bᵧ=+1), P(Aₓ=Bᵧ=+1), expanded
/// in the ±1 observable basis including the constant term.
pub fn i3322_terms() -> Vec<(NpaWord, f64)> {
    use Observable::{Alice, Bob};
    let mut terms = vec![(NpaWord::identity(), -1.0)];
    for setting in 0..2 {
        terms.push((NpaWord::reduce([Alice(setting)]), -0.25));
        terms.push((NpaWord::reduce([Bob(setting)]), 0.25));
    }
    for (x, row) in [[1, 1, 1], [1, 1, -1], [1, -1, 0]].into_iter().enumerate() {
        for (y, coefficient) in row.into_iter().enumerate().filter(|(_, c)| *c != 0) {
            terms.push((
                NpaWord::reduce([Alice(x), Bob(y)]),
                f64::from(coefficient) * 0.25,
            ));
        }
    }
    terms
}

impl NpaMatrix {
    /// Constructs the Hermitian CAS matrix using real moment coordinates with the given prefix.
    /// Adjoint pairs share both coordinates with opposite imaginary signs, and identity is 1.
    /// Use a distinct prefix for each independent relaxation.
    pub fn symbolic_matrix(&self, prefix: &str) -> Result<SymbolicExprMatrix, NpaError> {
        if prefix.len() > 128 {
            return Err(NpaError::MomentPrefixLength);
        }
        let indices: BTreeMap<_, _> = self.moments.iter().zip(0..).collect();
        let values: Vec<_> = self
            .moments
            .iter()
            .enumerate()
            .map(|(id, word)| {
                if id == 0 {
                    return Expr::integer(1);
                }
                let adjoint = indices[&word.adjoint()];
                let representative = usize::min(id, adjoint);
                let real = Expr::symbol(format!("{prefix}_re_{representative}"));
                if adjoint == id {
                    return real;
                }
                let imaginary = Expr::symbol(format!("{prefix}_im_{representative}"));
                Expr::add([
                    real,
                    Expr::mul([
                        Expr::integer(if id == representative { 1 } else { -1 }),
                        Expr::exact_constant(ExactConstant::ImaginaryUnit),
                        imaginary,
                    ]),
                ])
            })
            .collect();
        let n = self.dimension();
        Ok(SymbolicExprMatrix::from_triplets(
            n,
            n,
            self.entries
                .iter()
                .enumerate()
                .map(|(i, &id)| (i / n, i % n, values[id].clone())),
        )?)
    }
}

fn matrix_dimension(level: NpaLevel, alice: usize, bob: usize) -> Result<usize, NpaError> {
    let supported = 1..=MAX_NPA_SETTINGS_PER_PARTY;
    if !supported.contains(&alice) || !supported.contains(&bob) {
        return Err(NpaError::SettingCount { alice, bob });
    }
    let dimension = 1
        + alice
        + bob
        + match level {
            NpaLevel::One => 0,
            NpaLevel::OnePlusAb => alice * bob,
            NpaLevel::Two => alice * bob + alice * (alice - 1) + bob * (bob - 1),
        };
    if dimension > MAX_NPA_DIMENSION {
        return Err(NpaError::Dimension(dimension));
    }
    Ok(dimension)
}

fn row_basis(level: NpaLevel, alice: usize, bob: usize, dimension: usize) -> Vec<NpaWord> {
    use Observable::{Alice, Bob};

    let mut basis = Vec::with_capacity(dimension);
    basis.push(NpaWord::identity());
    basis.extend((0..alice).map(|i| NpaWord::reduce([Alice(i)])));
    basis.extend((0..bob).map(|i| NpaWord::reduce([Bob(i)])));
    if matches!(level, NpaLevel::OnePlusAb | NpaLevel::Two) {
        for i in 0..alice {
            for j in 0..bob {
                basis.push(NpaWord::reduce([Alice(i), Bob(j)]));
            }
        }
    }
    if level == NpaLevel::Two {
        basis.extend(same_party_pairs(alice, Alice));
        basis.extend(same_party_pairs(bob, Bob));
    }
    assert_eq!(
        basis.len(),
        dimension,
        "NPA dimension must match its row basis"
    );
    basis
}

fn same_party_pairs(
    settings: usize,
    observable: fn(usize) -> Observable,
) -> impl Iterator<Item = NpaWord> {
    (0..settings).flat_map(move |i| {
        (0..settings)
            .filter(move |&j| i != j)
            .map(move |j| NpaWord::reduce([observable(i), observable(j)]))
    })
}

/// Exact weighted square certificate for the CHSH operator bound.
mod certificate {
    use std::collections::{BTreeMap, btree_map::Entry};

    use num_rational::BigRational;
    use symrs_algebra::algebraic_number_field::{AlgebraicNumber, AlgebraicNumberField};
    use symrs_core::Expr;

    use super::{
        NpaWord,
        Observable::{Alice, Bob},
        chsh_terms,
    };

    /// The exact Tsirelson bound `2√2` for the absolute CHSH expectation.
    pub fn tsirelson_bound() -> Expr {
        let sqrt_two = Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 2.into()))
            .expect("2 has a real square root");
        Expr::mul([Expr::integer(2), sqrt_two])
    }

    /// Checks the exact identity `2√2 I − CHSH = (P₀†P₀ + P₁†P₁)/√2`.
    ///
    /// Here `CHSH = A₀B₀ + A₀B₁ + A₁B₀ − A₁B₁` and
    /// `Pₓ = Aₓ − (B₀ + (−1)^x B₁)/√2`. The opposite sign bound follows
    /// by reversing the signs of both of Alice’s observables.
    pub fn verify_tsirelson_sos() -> bool {
        let field = sqrt_two_field();
        expanded_sos(&field) == chsh_deficit(&field)
    }

    fn expanded_sos(field: &AlgebraicNumberField) -> BTreeMap<NpaWord, AlgebraicNumber> {
        let weight = sqrt_two_multiple(field, 1, 2);
        let minus_weight = sqrt_two_multiple(field, -1, 2);
        let mut expanded = BTreeMap::new();
        for (x, b1_coeff) in [(0, &minus_weight), (1, &weight)] {
            let square = [
                (NpaWord::reduce([Alice(x)]), field.one()),
                (NpaWord::reduce([Bob(0)]), minus_weight.clone()),
                (NpaWord::reduce([Bob(1)]), b1_coeff.clone()),
            ];
            for (lhs, a) in &square {
                for (rhs, b) in &square {
                    let coefficient = field_product(&weight, &field_product(a, b));
                    let word = lhs.adjoint().product(rhs);
                    match expanded.entry(word) {
                        Entry::Vacant(entry) => {
                            entry.insert(coefficient);
                        }
                        Entry::Occupied(mut entry) => {
                            let sum = entry
                                .get()
                                .add(&coefficient)
                                .expect("coefficients share the same field");
                            if sum.is_zero() {
                                entry.remove();
                            } else {
                                entry.insert(sum);
                            }
                        }
                    }
                }
            }
        }
        expanded
    }

    fn chsh_deficit(field: &AlgebraicNumberField) -> BTreeMap<NpaWord, AlgebraicNumber> {
        let mut expected = BTreeMap::from([(NpaWord::identity(), sqrt_two_multiple(field, 2, 1))]);
        for (word, coefficient) in chsh_terms() {
            expected.insert(
                word,
                field.from_rational(BigRational::from_integer((-coefficient).into())),
            );
        }
        expected
    }

    fn sqrt_two_field() -> AlgebraicNumberField {
        AlgebraicNumberField::new(vec![(-2).into(), 0.into(), 1.into()])
            .expect("x² − 2 is irreducible modulo 3")
    }

    fn sqrt_two_multiple(
        field: &AlgebraicNumberField,
        numerator: i32,
        denominator: i32,
    ) -> AlgebraicNumber {
        field
            .from_coefficients(vec![
                BigRational::from_integer(0.into()),
                BigRational::new(numerator.into(), denominator.into()),
            ])
            .expect("a linear polynomial represents a coefficient in Q(√2)")
    }

    fn field_product(a: &AlgebraicNumber, b: &AlgebraicNumber) -> AlgebraicNumber {
        a.multiply(b).expect("coefficients share the same field")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Observable::{Alice, Bob};

    #[test]
    fn level_dimensions_and_limits() {
        for (level, dimension) in [
            (NpaLevel::One, 5),
            (NpaLevel::OnePlusAb, 9),
            (NpaLevel::Two, 13),
        ] {
            let chsh = NpaMatrix::for_chsh(level).unwrap();
            assert_eq!(chsh.dimension(), dimension);
            assert_eq!(chsh, NpaMatrix::new(level, 2, 2).unwrap());
        }
        assert_eq!(NpaMatrix::new(NpaLevel::Two, 2, 3).unwrap().dimension(), 20);
        assert_eq!(
            NpaMatrix::new(NpaLevel::Two, 32, 32),
            Err(NpaError::Dimension(3073))
        );
        assert_eq!(
            NpaMatrix::new(NpaLevel::One, 0, usize::MAX),
            Err(NpaError::SettingCount {
                alice: 0,
                bob: usize::MAX
            })
        );
        assert_eq!(NpaWord::new(&[Alice(0); 5]), Err(NpaError::WordLength(5)));
        assert_eq!(
            NpaWord::new(&[Bob(32)]),
            Err(NpaError::SettingIndex(Bob(32)))
        );
    }

    #[test]
    fn moment_identification_preserves_noncommutativity_and_adjoint() {
        let matrix = NpaMatrix::new(NpaLevel::Two, 2, 2).unwrap();
        let idx =
            |letters: &[Observable]| matrix.basis_index(&NpaWord::new(letters).unwrap()).unwrap();
        let (a0, a1, b0, a0b0) = (
            idx(&[Alice(0)]),
            idx(&[Alice(1)]),
            idx(&[Bob(0)]),
            idx(&[Bob(0), Alice(0)]),
        );
        assert_eq!(matrix.entry(a0, b0), matrix.entry(b0, a0));
        assert_eq!(
            matrix.entry_moment_index(a0, b0),
            matrix.entry_moment_index(0, a0b0)
        );
        assert_ne!(matrix.entry(a0, a1), matrix.entry(a1, a0));
        assert_eq!(
            matrix.entry(a0, a1).unwrap().adjoint(),
            *matrix.entry(a1, a0).unwrap()
        );
        assert_eq!(
            NpaWord::new(&[Bob(1), Alice(1), Bob(1), Alice(1)]).unwrap(),
            NpaWord::identity()
        );
        for i in 0..matrix.dimension() {
            assert_eq!(matrix.entry_moment_index(i, i), Some(0));
            for j in 0..matrix.dimension() {
                assert_eq!(
                    matrix.entry(i, j).unwrap().adjoint(),
                    *matrix.entry(j, i).unwrap()
                );
            }
        }
        assert_eq!(matrix.entry(a1, usize::MAX), None);
        let a0a1 = idx(&[Alice(0), Alice(1)]);
        let b0b1 = idx(&[Bob(0), Bob(1)]);
        assert_eq!(
            matrix.entry(a0a1, b0b1),
            Some(&NpaWord::new(&[Alice(1), Alice(0), Bob(0), Bob(1)]).unwrap())
        );
    }

    #[test]
    fn tsirelson_sum_of_squares_is_exact() {
        assert!(verify_tsirelson_sos());
    }

    #[test]
    fn hermitian_cas_coordinates_share_conjugate_moments() {
        let moments = NpaMatrix::new(NpaLevel::OnePlusAb, 2, 2).unwrap();
        let matrix = moments.symbolic_matrix("test").unwrap();
        let i = moments
            .basis_index(&NpaWord::new(&[Alice(0)]).unwrap())
            .unwrap();
        let j = moments
            .basis_index(&NpaWord::new(&[Alice(1)]).unwrap())
            .unwrap();
        let sum = Expr::add([matrix.entry(i, j).unwrap(), matrix.entry(j, i).unwrap()]);
        let id = moments
            .entry_moment_index(i, j)
            .unwrap()
            .min(moments.entry_moment_index(j, i).unwrap());
        assert_eq!(
            sum,
            Expr::mul([Expr::integer(2), Expr::symbol(format!("test_re_{id}"))])
        );
        assert_eq!(matrix.entry(i, i).unwrap(), Expr::integer(1));
        for ((word, coefficient), (x, y, sign)) in
            chsh_terms()
                .into_iter()
                .zip([(0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, -1)])
        {
            let alice = NpaWord::new(&[Alice(x)]).unwrap();
            let bob = NpaWord::new(&[Bob(y)]).unwrap();
            assert_eq!(word, alice.multiply(&bob).unwrap());
            assert_eq!(coefficient, sign);
            assert!(moments.basis_index(&word).is_some());
        }
    }
}
