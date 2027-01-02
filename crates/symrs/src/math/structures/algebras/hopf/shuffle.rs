//! Word Hopf algebras and exact truncated signatures.
//!
//! The word basis identifies the two *graded dual* spaces, not their operations:
//! shuffle multiplication pairs with deconcatenation, and concatenation with
//! unshuffle. Signatures are series on the concatenation side.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::core::{GradedBasis, GradedConnectedHopf, HopfBudget, HopfElement, TensorElement};
use super::{HopfError, HopfLimits, Result};

/// A word in integer-labelled letters, graded by its length.
///
/// Each algebra checks that the letters lie in its own alphabet `0..alphabet_size`.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Word(Vec<usize>);

impl Word {
    /// Constructs a word from its letters in order.
    #[must_use]
    pub const fn new(letters: Vec<usize>) -> Self {
        Self(letters)
    }

    /// Returns the letters in order.
    #[must_use]
    pub fn letters(&self) -> &[usize] {
        &self.0
    }
}

impl GradedBasis for Word {
    fn degree(&self) -> usize {
        self.0.len()
    }
}

/// Shuffle product and deconcatenation coproduct on a finite alphabet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShuffleAlgebra {
    alphabet_size: usize,
}

impl ShuffleAlgebra {
    /// Uses the alphabet `0..alphabet_size` (possibly empty).
    #[must_use]
    pub const fn new(alphabet_size: usize) -> Self {
        Self { alphabet_size }
    }
}

impl GradedConnectedHopf for ShuffleAlgebra {
    type Basis = Word;

    fn unit(&self) -> Word {
        Word::default()
    }

    fn multiply_basis(
        &self,
        left: &Word,
        right: &Word,
        budget: &mut HopfBudget,
    ) -> Result<HopfElement<Word>> {
        check_word(left, self.alphabet_size, budget)?;
        check_word(right, self.alphabet_size, budget)?;
        let degree = checked_sum(left, right, budget)?;
        let mut result = HopfElement::new();
        for_each_selection(degree, left.degree(), budget, |selected, budget| {
            let mut letters = Vec::with_capacity(degree);
            let mut right_start = 0;
            for (left_index, &position) in selected.iter().enumerate() {
                let right_end = position - left_index;
                letters.extend_from_slice(&right.0[right_start..right_end]);
                letters.push(left.0[left_index]);
                right_start = right_end;
            }
            letters.extend_from_slice(&right.0[right_start..]);
            result.add_term(Word(letters), BigRational::one());
            budget.check_terms(result.len())
        })?;
        Ok(result)
    }

    fn reduced_coproduct_basis(
        &self,
        basis: &Word,
        budget: &mut HopfBudget,
    ) -> Result<TensorElement<Word>> {
        check_word(basis, self.alphabet_size, budget)?;
        budget.check_terms(basis.degree().saturating_sub(1))?;
        let mut result = TensorElement::new();
        for cut in 1..basis.degree() {
            budget.spend(basis.degree())?;
            let (left, right) = basis.0.split_at(cut);
            result.add_term(
                (Word(left.to_vec()), Word(right.to_vec())),
                BigRational::one(),
            );
        }
        Ok(result)
    }

    fn antipode(&self, value: &HopfElement<Word>, limits: HopfLimits) -> Result<HopfElement<Word>> {
        signed_reversals(value, self.alphabet_size, limits)
    }

    fn antipode_on_basis(
        &self,
        basis: &Word,
        budget: &mut HopfBudget,
    ) -> Result<HopfElement<Word>> {
        signed_reversal(basis, self.alphabet_size, budget)
    }
}

/// Concatenation product and unshuffle coproduct on a finite alphabet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorAlgebra {
    alphabet_size: usize,
}

impl TensorAlgebra {
    /// Uses the alphabet `0..alphabet_size` (possibly empty).
    #[must_use]
    pub const fn new(alphabet_size: usize) -> Self {
        Self { alphabet_size }
    }

    /// Projects onto words of length at most `order`, including the empty word.
    ///
    /// # Errors
    /// Returns an error if a retained word uses a letter outside the alphabet
    /// or the order, input support or work exceeds `limits`.
    pub fn truncate(
        &self,
        series: &HopfElement<Word>,
        order: usize,
        limits: HopfLimits,
    ) -> Result<HopfElement<Word>> {
        self.truncate_with_budget(series, order, &mut HopfBudget::new(limits))
    }

    /// Forms the exact concatenation product through degree `order`.
    ///
    /// For signatures of successive paths, the path on the left is traversed first.
    ///
    /// # Errors
    /// Returns an error for retained letters outside the alphabet or exhausted limits.
    pub fn chen_product(
        &self,
        first: &HopfElement<Word>,
        second: &HopfElement<Word>,
        order: usize,
        limits: HopfLimits,
    ) -> Result<HopfElement<Word>> {
        self.chen_product_with_budget(first, second, order, &mut HopfBudget::new(limits))
    }

    /// Checks that `whole` agrees with `first` concatenated with `second` through `order`.
    ///
    /// This compares coefficients exactly; it does not check group-likeness.
    ///
    /// # Errors
    /// Returns an error for retained letters outside the alphabet or exhausted limits.
    pub fn verify_chen_identity(
        &self,
        first: &HopfElement<Word>,
        second: &HopfElement<Word>,
        whole: &HopfElement<Word>,
        order: usize,
        limits: HopfLimits,
    ) -> Result<bool> {
        let mut budget = HopfBudget::new(limits);
        let whole = self.truncate_with_budget(whole, order, &mut budget)?;
        let product = self.chen_product_with_budget(first, second, order, &mut budget)?;
        budget.spend(product.len())?;
        Ok(whole == product)
    }

    /// Computes the straight segment signature `exp(displacement)` through degree `order`.
    ///
    /// # Errors
    /// Returns an error if the displacement dimension differs from the alphabet size
    /// or a resource limit is exceeded.
    pub fn segment_signature(
        &self,
        displacement: &[BigRational],
        order: usize,
        limits: HopfLimits,
    ) -> Result<HopfElement<Word>> {
        if displacement.len() != self.alphabet_size {
            return Err(HopfError::Invalid(
                "segment dimension differs from alphabet size",
            ));
        }
        let mut budget = HopfBudget::new(limits);
        budget.check_degree(order)?;
        budget.check_terms(1)?;
        let mut result = HopfElement::basis(self.unit());
        if order == 0 {
            return Ok(result);
        }
        budget.spend(displacement.len())?;
        let mut increment = HopfElement::new();
        for (letter, coordinate) in displacement
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
        {
            increment.add_term(Word(vec![letter]), coordinate.clone());
            budget.check_terms(increment.len())?;
        }
        let mut power = result.clone();
        let mut factorial = BigInt::one();
        for k in 1..=order {
            power = concat_truncated(&power, &increment, k, &mut budget)?;
            if power.is_empty() {
                break;
            }
            factorial *= BigInt::from(k);
            let scale = BigRational::new(BigInt::one(), factorial.clone());
            add_scaled(&mut result, &power, &scale, &mut budget)?;
        }
        Ok(result)
    }

    /// Tests the shuffle identities through total degree `order`.
    ///
    /// Equivalently, checks `Δ_unshuffle(S) = S ⊗ S` in bidegrees `(i, j)` with
    /// `i + j <= order`, including the condition that the constant is one.
    ///
    /// # Errors
    /// Returns an error for retained letters outside the alphabet or exhausted limits.
    pub fn is_group_like(
        &self,
        series: &HopfElement<Word>,
        order: usize,
        limits: HopfLimits,
    ) -> Result<bool> {
        let mut budget = HopfBudget::new(limits);
        let mut series = self.truncate_with_budget(series, order, &mut budget)?;
        if !series.coefficient(&self.unit()).is_one() {
            return Ok(false);
        }
        series.add_term(self.unit(), -BigRational::one());
        let mut reduced = TensorElement::new();
        for (word, coefficient) in series.terms() {
            let terms = unshuffle_reduced(word, &mut budget)?;
            for (key, multiplicity) in terms.terms() {
                budget.step()?;
                reduced.add_term(key.clone(), coefficient * multiplicity);
                budget.check_terms(reduced.len())?;
            }
        }
        let mut remaining = reduced.len();
        for (left, a) in series.terms() {
            for (right, b) in series.terms() {
                budget.step()?;
                if right.degree() > order - left.degree() {
                    continue;
                }
                if remaining == 0 || reduced.coefficient(&(left.clone(), right.clone())) != a * b {
                    return Ok(false);
                }
                remaining -= 1;
            }
        }
        Ok(remaining == 0)
    }

    /// Computes the concatenation logarithm of a unit-constant series.
    ///
    /// When the input is [group-like](Self::is_group_like) through `order`, the output
    /// is a Lie series through that order. This does not recheck group-likeness.
    ///
    /// # Errors
    /// Returns an error if the constant coefficient is not one, a retained letter
    /// is outside the alphabet, or a resource limit is exceeded.
    pub fn log_signature(
        &self,
        signature: &HopfElement<Word>,
        order: usize,
        limits: HopfLimits,
    ) -> Result<HopfElement<Word>> {
        let mut budget = HopfBudget::new(limits);
        let mut tail = self.truncate_with_budget(signature, order, &mut budget)?;
        let unit = self.unit();
        if !tail.coefficient(&unit).is_one() {
            return Err(HopfError::Invalid(
                "signature constant coefficient must be one",
            ));
        }
        tail.add_term(unit, -BigRational::one());
        let mut result = HopfElement::new();
        let mut power = tail.clone();
        for k in 1..=order {
            if power.is_empty() {
                break;
            }
            let sign = if k.is_multiple_of(2) {
                -BigInt::one()
            } else {
                BigInt::one()
            };
            let scale = BigRational::new(sign, BigInt::from(k));
            add_scaled(&mut result, &power, &scale, &mut budget)?;
            if k < order {
                power = concat_truncated(&power, &tail, order, &mut budget)?;
            }
        }
        Ok(result)
    }

    /// Applies the normalized left-nested Dynkin projection through degree `order`.
    ///
    /// In degree `n > 0` it takes the left-nested commutator divided by `n`,
    /// e.g. `[[x1,x2],x3]/3` with `[a,b] = a b - b a`. It kills degree zero.
    /// Its restriction to homogeneous Lie elements of positive degree is the identity.
    /// The output is in the word basis rather than a Hall or Lyndon coordinate system.
    ///
    /// # Errors
    /// Returns an error for retained letters outside the alphabet or exhausted limits.
    pub fn dynkin_projection(
        &self,
        series: &HopfElement<Word>,
        order: usize,
        limits: HopfLimits,
    ) -> Result<HopfElement<Word>> {
        let mut budget = HopfBudget::new(limits);
        let series = self.truncate_with_budget(series, order, &mut budget)?;
        let mut result = HopfElement::new();
        for (word, coefficient) in series.terms() {
            let Some((&first, rest)) = word.letters().split_first() else {
                continue;
            };
            let bracket = left_nested_bracket(first, rest, &mut budget)?;
            let scale = coefficient / BigRational::from_integer(BigInt::from(word.degree()));
            add_scaled(&mut result, &bracket, &scale, &mut budget)?;
        }
        Ok(result)
    }

    fn chen_product_with_budget(
        &self,
        first: &HopfElement<Word>,
        second: &HopfElement<Word>,
        order: usize,
        budget: &mut HopfBudget,
    ) -> Result<HopfElement<Word>> {
        let first = self.truncate_with_budget(first, order, budget)?;
        let second = self.truncate_with_budget(second, order, budget)?;
        concat_truncated(&first, &second, order, budget)
    }

    fn truncate_with_budget(
        &self,
        series: &HopfElement<Word>,
        order: usize,
        budget: &mut HopfBudget,
    ) -> Result<HopfElement<Word>> {
        budget.check_degree(order)?;
        budget.check_terms(series.len())?;
        let mut result = HopfElement::new();
        for (word, coefficient) in series.terms() {
            budget.step()?;
            if word.degree() <= order {
                check_word(word, self.alphabet_size, budget)?;
                result.add_term(word.clone(), coefficient.clone());
            }
        }
        Ok(result)
    }
}

impl GradedConnectedHopf for TensorAlgebra {
    type Basis = Word;

    fn unit(&self) -> Word {
        Word::default()
    }

    fn multiply_basis(
        &self,
        left: &Word,
        right: &Word,
        budget: &mut HopfBudget,
    ) -> Result<HopfElement<Word>> {
        check_word(left, self.alphabet_size, budget)?;
        check_word(right, self.alphabet_size, budget)?;
        checked_sum(left, right, budget)?;
        budget.step()?;
        budget.check_terms(1)?;
        Ok(HopfElement::basis(concat(left, right)))
    }

    fn reduced_coproduct_basis(
        &self,
        basis: &Word,
        budget: &mut HopfBudget,
    ) -> Result<TensorElement<Word>> {
        check_word(basis, self.alphabet_size, budget)?;
        unshuffle_reduced(basis, budget)
    }

    fn antipode(&self, value: &HopfElement<Word>, limits: HopfLimits) -> Result<HopfElement<Word>> {
        signed_reversals(value, self.alphabet_size, limits)
    }

    fn antipode_on_basis(
        &self,
        basis: &Word,
        budget: &mut HopfBudget,
    ) -> Result<HopfElement<Word>> {
        signed_reversal(basis, self.alphabet_size, budget)
    }
}

fn check_word(word: &Word, alphabet_size: usize, budget: &mut HopfBudget) -> Result<()> {
    budget.check_degree(word.degree())?;
    budget.spend(word.degree())?;
    if word.0.iter().any(|&letter| letter >= alphabet_size) {
        return Err(HopfError::Invalid("word letter outside the alphabet"));
    }
    Ok(())
}

fn checked_sum(left: &Word, right: &Word, budget: &mut HopfBudget) -> Result<usize> {
    let degree = left
        .degree()
        .checked_add(right.degree())
        .ok_or(HopfError::LimitExceeded("degree"))?;
    budget.check_degree(degree)?;
    Ok(degree)
}

// Enumerate positions rather than letter values: repeated letters retain their multiplicities.
fn for_each_selection(
    degree: usize,
    size: usize,
    budget: &mut HopfBudget,
    mut visit: impl FnMut(&[usize], &mut HopfBudget) -> Result<()>,
) -> Result<()> {
    let mut selected: Vec<_> = (0..size).collect();
    let slack = degree - size;
    loop {
        budget.spend(degree.max(1))?;
        visit(&selected, budget)?;
        let Some(pivot) = (0..size).rfind(|&index| selected[index] < slack + index) else {
            return Ok(());
        };
        let next = selected[pivot] + 1;
        for (offset, position) in selected[pivot..].iter_mut().enumerate() {
            *position = next + offset;
        }
    }
}

fn unshuffle_reduced(basis: &Word, budget: &mut HopfBudget) -> Result<TensorElement<Word>> {
    let degree = basis.degree();
    let mut result = TensorElement::new();
    for size in 1..degree {
        for_each_selection(degree, size, budget, |selected, budget| {
            let mut left = Vec::with_capacity(size);
            let mut right = Vec::with_capacity(degree - size);
            let mut start = 0;
            for &position in selected {
                right.extend_from_slice(&basis.0[start..position]);
                left.push(basis.0[position]);
                start = position + 1;
            }
            right.extend_from_slice(&basis.0[start..]);
            result.add_term((Word(left), Word(right)), BigRational::one());
            budget.check_terms(result.len())
        })?;
    }
    Ok(result)
}

fn signed_reversals(
    value: &HopfElement<Word>,
    alphabet_size: usize,
    limits: HopfLimits,
) -> Result<HopfElement<Word>> {
    let mut budget = HopfBudget::new(limits);
    budget.check_terms(value.len())?;
    let mut result = HopfElement::new();
    for (word, coefficient) in value.terms() {
        reverse_term(&mut result, word, coefficient, alphabet_size, &mut budget)?;
    }
    Ok(result)
}

fn signed_reversal(
    word: &Word,
    alphabet_size: usize,
    budget: &mut HopfBudget,
) -> Result<HopfElement<Word>> {
    budget.check_terms(1)?;
    let mut result = HopfElement::new();
    reverse_term(
        &mut result,
        word,
        &BigRational::one(),
        alphabet_size,
        budget,
    )?;
    Ok(result)
}

fn reverse_term(
    result: &mut HopfElement<Word>,
    word: &Word,
    coefficient: &BigRational,
    alphabet_size: usize,
    budget: &mut HopfBudget,
) -> Result<()> {
    check_word(word, alphabet_size, budget)?;
    budget.step()?;
    let weight = if word.degree().is_multiple_of(2) {
        coefficient.clone()
    } else {
        -coefficient
    };
    result.add_term(Word(word.0.iter().rev().copied().collect()), weight);
    Ok(())
}

fn concat_truncated(
    left: &HopfElement<Word>,
    right: &HopfElement<Word>,
    order: usize,
    budget: &mut HopfBudget,
) -> Result<HopfElement<Word>> {
    let mut result = HopfElement::new();
    for (a, coefficient_a) in left.terms() {
        for (b, coefficient_b) in right.terms() {
            budget.step()?;
            if b.degree() <= order - a.degree() {
                result.add_term(concat(a, b), coefficient_a * coefficient_b);
                budget.check_terms(result.len())?;
            }
        }
    }
    Ok(result)
}

fn concat(left: &Word, right: &Word) -> Word {
    Word([left.letters(), right.letters()].concat())
}

fn add_scaled(
    result: &mut HopfElement<Word>,
    series: &HopfElement<Word>,
    scale: &BigRational,
    budget: &mut HopfBudget,
) -> Result<()> {
    for (word, coefficient) in series.terms() {
        budget.step()?;
        result.add_term(word.clone(), coefficient * scale);
        budget.check_terms(result.len())?;
    }
    Ok(())
}

fn left_nested_bracket(
    first: usize,
    rest: &[usize],
    budget: &mut HopfBudget,
) -> Result<HopfElement<Word>> {
    let mut bracket = HopfElement::basis(Word(vec![first]));
    for &letter in rest {
        let mut next = HopfElement::new();
        let letter = Word(vec![letter]);
        for (word, coefficient) in bracket.terms() {
            budget.spend(2)?;
            next.add_term(concat(word, &letter), coefficient.clone());
            budget.check_terms(next.len())?;
            next.add_term(concat(&letter, word), -coefficient);
            budget.check_terms(next.len())?;
        }
        bracket = next;
        if bracket.is_empty() {
            break;
        }
    }
    Ok(bracket)
}
