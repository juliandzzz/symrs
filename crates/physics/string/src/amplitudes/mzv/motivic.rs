//! Motivic multiple zeta values in Brown’s f-alphabet through weight 8.
//!
//! The isomorphism is noncanonical; we take Brown’s normalization
//! ([arXiv:1102.1310](https://arxiv.org/abs/1102.1310), §6.1), in which the
//! ascending-index ζ(3,5) maps to −5 f₅f₃. Odd letters form shuffle words;
//! the even generator f₂ is a separate central polynomial variable.

use std::collections::{BTreeMap, btree_map::Entry};
use std::ops::AddAssign;

use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use super::{Mzv, MzvError, MzvGenerator, MzvPolynomial, word_product};

const MAX_WEIGHT: u64 = 8;

/// An f-alphabet input outside the supported alphabet or weight range.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum MotivicError {
    #[error("f-alphabet weight {weight} exceeds the supported maximum of {MAX_WEIGHT}")]
    UnsupportedWeight { weight: u64 },
    #[error("f_{0} is not an odd f-alphabet letter")]
    InvalidOddLetter(u32),
    #[error(transparent)]
    Reduction(#[from] MzvError),
}

/// A rational linear combination of words `f₂^k f_{i₁} … f_{iᵣ}`.
///
/// The default value is zero. Terms have total weight at most eight.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[must_use]
pub struct FAlphabet(BTreeMap<FWord, BigRational>);

/// An ordered word in the odd generators, times a power of central f₂.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct FWord {
    f2_power: u32,
    odd: Vec<u32>,
}

/// The motivic coaction in the odd (de Rham) alphabet tensored with the full alphabet.
#[derive(Clone, Debug, Eq, PartialEq)]
#[must_use]
pub struct FCoaction(BTreeMap<(Vec<u32>, FWord), BigRational>);

/// Map an exact reduced MZV polynomial into the f-alphabet.
///
/// # Errors
/// Returns an error if any nonzero monomial has weight above eight.
pub fn phi(polynomial: &MzvPolynomial) -> Result<FAlphabet, MotivicError> {
    let mut result = FAlphabet::default();
    for (monomial, coefficient) in polynomial.terms() {
        check_weight(monomial.weight())?;
        let mut image = FAlphabet::monomial(0, &[], coefficient.clone());
        for (generator, power) in monomial.powers() {
            let factor = generator_image(generator);
            for _ in 0..power {
                image = image.shuffle_product(&factor);
            }
        }
        result += &image;
    }
    Ok(result)
}

impl FAlphabet {
    /// A single f-word with coefficient one; `from_word(0, &[])` is the unit.
    ///
    /// # Errors
    /// Returns an error if an odd letter is not odd and at least three, or
    /// if the total weight exceeds eight.
    pub fn from_word(f2_power: u32, odd_letters: &[u32]) -> Result<Self, MotivicError> {
        let mut weight = 2 * u64::from(f2_power);
        check_weight(weight)?;
        for &letter in odd_letters {
            if letter < 3 || letter.is_multiple_of(2) {
                return Err(MotivicError::InvalidOddLetter(letter));
            }
            weight += u64::from(letter);
            check_weight(weight)?;
        }
        Ok(Self::monomial(f2_power, odd_letters, BigRational::one()))
    }

    /// Map a product of depth-one motivic zetas with the given weights.
    ///
    /// An empty input represents the unit. Even zetas use the same Euler
    /// normalization as the reduced MZV polynomial.
    ///
    /// # Errors
    /// Returns an error for a depth-one weight below two or a total above eight.
    pub fn zeta_product(weights: &[u32]) -> Result<Self, MotivicError> {
        let mut polynomial = MzvPolynomial::one();
        let mut weight = 0;
        for &index in weights {
            weight += u64::from(index);
            check_weight(weight)?;
            let factor = Mzv::new(vec![index])?.reduce()?;
            polynomial = polynomial.times(&factor);
        }
        phi(&polynomial)
    }

    /// Iterate over the nonzero word coefficients in deterministic order.
    pub fn terms(&self) -> impl Iterator<Item = (&FWord, &BigRational)> {
        self.0.iter()
    }

    /// Multiply using the shuffle product on odd words and ordinary powers of f₂.
    ///
    /// # Errors
    /// Returns an error if a nonzero product exceeds weight eight.
    pub fn times(&self, rhs: &Self) -> Result<Self, MotivicError> {
        check_weight(self.max_weight() + rhs.max_weight())?;
        Ok(self.shuffle_product(rhs))
    }

    /// Multiply every word coefficient by the given rational.
    pub fn scaled(&self, scalar: &BigRational) -> Self {
        if scalar.is_zero() {
            return Self::default();
        }
        Self(
            self.terms()
                .map(|(word, c)| (word.clone(), c * scalar))
                .collect(),
        )
    }

    /// Deconcatenate each odd word, putting all powers of f₂ in the right factor.
    pub fn coaction(&self) -> FCoaction {
        FCoaction(
            self.terms()
                .flat_map(|(word, coefficient)| {
                    word.deconcatenations().map(move |(prefix, suffix)| {
                        (
                            (
                                prefix.to_vec(),
                                FWord {
                                    f2_power: word.f2_power,
                                    odd: suffix.to_vec(),
                                },
                            ),
                            coefficient.clone(),
                        )
                    })
                })
                .collect(),
        )
    }

    /// Brown’s single-valued map: kill f₂ and sum `u shuffle reverse(v)` over
    /// every deconcatenation `w = uv` of the remaining odd words.
    /// See [arXiv:1309.5309](https://arxiv.org/abs/1309.5309), eq. (7.3).
    pub fn single_valued(&self) -> Self {
        let mut result = Self::default();
        for (word, coefficient) in self.terms().filter(|(word, _)| word.f2_power == 0) {
            for (prefix, suffix) in word.deconcatenations() {
                let reversed: Vec<_> = suffix.iter().rev().copied().collect();
                result.add_shuffles(0, prefix, &reversed, coefficient);
            }
        }
        result
    }

    fn monomial(f2_power: u32, odd: &[u32], coefficient: BigRational) -> Self {
        Self(BTreeMap::from([(
            FWord {
                f2_power,
                odd: odd.to_vec(),
            },
            coefficient,
        )]))
    }

    fn max_weight(&self) -> u64 {
        self.0
            .keys()
            .map(|word| {
                2 * u64::from(word.f2_power) + word.odd.iter().copied().map(u64::from).sum::<u64>()
            })
            .fold(0, u64::max)
    }

    fn shuffle_product(&self, rhs: &Self) -> Self {
        let mut result = Self::default();
        for (left, a) in self.terms() {
            for (right, b) in rhs.terms() {
                result.add_shuffles(
                    left.f2_power + right.f2_power,
                    &left.odd,
                    &right.odd,
                    &(a * b),
                );
            }
        }
        result
    }

    fn add_shuffles(
        &mut self,
        f2_power: u32,
        left: &[u32],
        right: &[u32],
        coefficient: &BigRational,
    ) {
        for (odd, multiplicity) in word_product(left, right, None) {
            self.add_term(FWord { f2_power, odd }, &(coefficient * multiplicity));
        }
    }

    fn add_term(&mut self, word: FWord, coefficient: &BigRational) {
        match self.0.entry(word) {
            Entry::Vacant(entry) => {
                entry.insert(coefficient.clone());
            }
            Entry::Occupied(mut entry) => {
                *entry.get_mut() += coefficient;
                if entry.get().is_zero() {
                    entry.remove();
                }
            }
        }
    }
}

impl AddAssign<&Self> for FAlphabet {
    fn add_assign(&mut self, rhs: &Self) {
        for (word, coefficient) in rhs.terms() {
            self.add_term(word.clone(), coefficient);
        }
    }
}

impl FWord {
    /// Exponent of the central generator, not part of the shuffle word.
    pub fn f2_power(&self) -> u32 {
        self.f2_power
    }

    /// Indices of the odd letters in their given order.
    pub fn odd_letters(&self) -> &[u32] {
        &self.odd
    }

    fn deconcatenations(&self) -> impl Iterator<Item = (&[u32], &[u32])> {
        (0..=self.odd.len()).map(|cut| self.odd.split_at(cut))
    }
}

impl FCoaction {
    /// Iterate over `(de Rham word, motivic word, coefficient)` terms.
    pub fn terms(&self) -> impl Iterator<Item = (&[u32], &FWord, &BigRational)> {
        self.0
            .iter()
            .map(|((left, right), coefficient)| (left.as_slice(), right, coefficient))
    }
}

fn generator_image(generator: MzvGenerator) -> FAlphabet {
    match generator {
        MzvGenerator::Z2 => FAlphabet::monomial(1, &[], BigRational::one()),
        MzvGenerator::Z3 | MzvGenerator::Z5 | MzvGenerator::Z7 => {
            FAlphabet::monomial(0, &[generator.weight()], BigRational::one())
        }
        MzvGenerator::Z35 => {
            FAlphabet::monomial(0, &[5, 3], BigRational::from_integer((-5).into()))
        }
        MzvGenerator::Z9 | MzvGenerator::Z37 => unreachable!("monomial weight was checked in phi"),
    }
}

fn check_weight(weight: u64) -> Result<(), MotivicError> {
    if weight > MAX_WEIGHT {
        return Err(MotivicError::UnsupportedWeight { weight });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_eight_shuffle_retains_both_independent_word_orders() -> Result<(), MotivicError> {
        let f35 = FAlphabet::from_word(0, &[3, 5])?;
        let f53 = FAlphabet::from_word(0, &[5, 3])?;
        let mut both = f35.clone();
        both += &f53;
        assert_ne!(f35, f53);
        assert_eq!(FAlphabet::zeta_product(&[3, 5])?, both);
        assert_eq!(FAlphabet::zeta_product(&[5, 3])?, both);

        let z35 = phi(&Mzv::new(vec![3, 5])?.reduce()?)?;
        assert_eq!(z35, f53.scaled(&integer(-5)));

        let z53 = phi(&Mzv::new(vec![5, 3])?.reduce()?)?;
        let mut expected = f35;
        expected += &f53.scaled(&integer(6));
        expected +=
            &FAlphabet::from_word(4, &[])?.scaled(&BigRational::new((-24).into(), 175.into()));
        assert_eq!(z53, expected);
        Ok(())
    }

    #[test]
    fn products_count_repeated_letters_but_do_not_shuffle_f2() -> Result<(), MotivicError> {
        assert_eq!(
            FAlphabet::zeta_product(&[3, 2, 3])?,
            FAlphabet::from_word(1, &[3, 3])?.scaled(&integer(2)),
        );
        assert_eq!(
            FAlphabet::zeta_product(&[4, 4])?,
            FAlphabet::from_word(4, &[])?.scaled(&BigRational::new(4.into(), 25.into())),
        );
        Ok(())
    }

    #[test]
    fn coaction_splits_only_the_odd_word_in_prefix_order() -> Result<(), MotivicError> {
        let word = FAlphabet::from_word(1, &[3, 3])?;
        let cuts = word.coaction();
        let actual: Vec<_> = cuts
            .terms()
            .map(|(left, right, c)| (left, right.f2_power(), right.odd_letters(), c.clone()))
            .collect();
        assert_eq!(
            actual,
            [
                (&[][..], 1, &[3, 3][..], integer(1)),
                (&[3][..], 1, &[3][..], integer(1)),
                (&[3, 3][..], 1, &[][..], integer(1)),
            ],
        );

        let z35 = phi(&Mzv::new(vec![3, 5])?.reduce()?)?;
        let cuts = z35.coaction();
        assert!(cuts.terms().any(|(left, right, c)| {
            left == [5] && right.f2_power() == 0 && right.odd_letters() == [3] && *c == integer(-5)
        }));
        assert!(!cuts.terms().any(|(left, _, _)| left == [3]));
        Ok(())
    }

    #[test]
    fn coaction_is_coassociative_on_mixed_words_and_central_powers() -> Result<(), MotivicError> {
        let mut input = FAlphabet::from_word(0, &[3, 5])?;
        input += &FAlphabet::from_word(0, &[5, 3])?.scaled(&integer(-3));
        input += &FAlphabet::from_word(1, &[3, 3])?.scaled(&integer(5));
        input += &FAlphabet::from_word(4, &[])?.scaled(&integer(7));

        let mut left_assoc = BTreeMap::new();
        let mut right_assoc = BTreeMap::new();
        for (left, right, c) in input.coaction().terms() {
            for cut in 0..=left.len() {
                let (prefix, suffix) = left.split_at(cut);
                left_assoc.insert((prefix.to_vec(), suffix.to_vec(), right.clone()), c.clone());
            }
            let right = FAlphabet::from_word(right.f2_power(), right.odd_letters())?;
            for (middle, tail, d) in right.coaction().terms() {
                right_assoc.insert((left.to_vec(), middle.to_vec(), tail.clone()), c * d);
            }
        }
        assert_eq!(left_assoc.len(), 19);
        assert_eq!(left_assoc, right_assoc);
        Ok(())
    }

    #[test]
    fn single_valued_is_shuffle_reversal_and_annihilates_f2() -> Result<(), MotivicError> {
        let one = FAlphabet::zeta_product(&[])?;
        assert_eq!(one.single_valued(), one);
        assert_eq!(
            FAlphabet::zeta_product(&[3])?.single_valued(),
            FAlphabet::from_word(0, &[3])?.scaled(&integer(2))
        );
        assert_eq!(
            FAlphabet::zeta_product(&[2, 3, 3])?.single_valued(),
            FAlphabet::default()
        );
        assert_eq!(
            FAlphabet::zeta_product(&[8])?.single_valued(),
            FAlphabet::default()
        );

        let f35 = FAlphabet::from_word(0, &[3, 5])?;
        let f53 = FAlphabet::from_word(0, &[5, 3])?;
        let mut expected = f35.scaled(&integer(2));
        expected += &f53.scaled(&integer(2));
        assert_eq!(f35.single_valued(), expected);
        assert_eq!(f53.single_valued(), expected);
        assert_eq!(
            FAlphabet::from_word(0, &[3, 3])?.single_valued(),
            FAlphabet::from_word(0, &[3, 3])?.scaled(&integer(4)),
        );
        Ok(())
    }

    #[test]
    fn single_valued_zeta_35_is_minus_ten_times_zeta_3_zeta_5() -> Result<(), MotivicError> {
        let z35 = phi(&Mzv::new(vec![3, 5])?.reduce()?)?;
        let product = FAlphabet::zeta_product(&[3, 5])?;
        assert_eq!(z35.single_valued(), product.scaled(&integer(-10)));
        assert_eq!(
            product.single_valued(),
            FAlphabet::zeta_product(&[3])?
                .single_valued()
                .times(&FAlphabet::zeta_product(&[5])?.single_valued())?,
        );
        Ok(())
    }

    #[test]
    fn zero_and_unsupported_weights_are_canonical() -> Result<(), MotivicError> {
        let f7 = FAlphabet::from_word(0, &[7])?;
        let mut sum = f7.clone();
        sum += &f7.scaled(&integer(-1));
        assert_eq!(sum, FAlphabet::default());
        assert_eq!(sum.terms().count(), 0);
        assert!(matches!(
            f7.times(&f7),
            Err(MotivicError::UnsupportedWeight { weight: 14 })
        ));
        assert!(matches!(
            phi(&MzvPolynomial::generator(MzvGenerator::Z9)),
            Err(MotivicError::UnsupportedWeight { weight: 9 })
        ));
        assert!(matches!(
            FAlphabet::zeta_product(&[2, 7]),
            Err(MotivicError::UnsupportedWeight { weight: 9 })
        ));
        assert!(matches!(
            FAlphabet::from_word(0, &[2]),
            Err(MotivicError::InvalidOddLetter(2))
        ));
        assert!(matches!(
            FAlphabet::from_word(u32::MAX, &[]),
            Err(MotivicError::UnsupportedWeight { .. })
        ));
        assert!(matches!(
            FAlphabet::zeta_product(&[1]),
            Err(MotivicError::Reduction(_))
        ));
        Ok(())
    }

    fn integer(n: i32) -> BigRational {
        BigRational::from_integer(n.into())
    }
}
