//! Exact sparse polynomials in noncommuting generators over scalar expressions.

use std::collections::BTreeMap;

use num_traits::Zero;
use thiserror::Error;

use crate::Expr;

/// A word in free generators, ordered lexicographically by its generator values.
///
/// The empty word is the multiplicative identity. Generator order is supplied
/// by the caller's Ord implementation and is never changed by algebraic
/// operations.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FreeAssociativeWord<Generator> {
    generators: Box<[Generator]>,
}

impl<Generator> FreeAssociativeWord<Generator> {
    /// Creates a word from its ordered generator sequence.
    pub fn new(generators: impl IntoIterator<Item = Generator>) -> Self {
        Self {
            generators: generators.into_iter().collect(),
        }
    }

    /// Returns the generator sequence in multiplication order.
    pub fn generators(&self) -> &[Generator] {
        &self.generators
    }

    /// Returns the number of generators in the word.
    pub fn len(&self) -> usize {
        self.generators.len()
    }

    /// Returns whether this is the empty word.
    pub fn is_empty(&self) -> bool {
        self.generators.is_empty()
    }
}

/// Resource limits for constructing and multiplying free-algebra polynomials.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NoncommutativeLimits {
    /// Maximum combined input terms or retained output terms in one operation.
    pub max_terms: usize,
    /// Maximum number of generators in a retained or newly formed word.
    pub max_word_length: usize,
    /// Maximum number of term-pair products considered by one multiplication.
    pub max_multiplication_pairs: usize,
}

impl NoncommutativeLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_terms: usize::MAX,
            max_word_length: usize::MAX,
            max_multiplication_pairs: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_terms(mut self, value: usize) -> Self {
        self.max_terms = value;
        self
    }

    #[must_use]
    pub const fn with_max_word_length(mut self, value: usize) -> Self {
        self.max_word_length = value;
        self
    }

    #[must_use]
    pub const fn with_max_multiplication_pairs(mut self, value: usize) -> Self {
        self.max_multiplication_pairs = value;
        self
    }
}

/// Default bounds for free associative algebra operations.
pub const DEFAULT_NONCOMMUTATIVE_LIMITS: NoncommutativeLimits = NoncommutativeLimits::unbounded();

impl Default for NoncommutativeLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// A resource whose limit prevented a noncommutative operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NoncommutativeResource {
    /// Number of combined input or output terms.
    Terms,
    /// Length of a free word.
    WordLength,
    /// Number of pairwise term products during multiplication.
    MultiplicationPairs,
}

/// Errors returned when a free associative polynomial operation exceeds limits.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum NoncommutativeError {
    /// A requested operation exceeded a configured resource limit.
    #[error("{resource:?} limit exceeded: requested {requested}, maximum {maximum}")]
    ResourceLimitExceeded {
        /// The limited resource.
        resource: NoncommutativeResource,
        /// The configured maximum.
        maximum: usize,
        /// The requested amount, or usize::MAX if it overflowed.
        requested: usize,
    },
}

/// A finite sparse polynomial in free noncommuting generators over Expr.
///
/// The generator type is generic but must have a stable total Ord. Scalar
/// coefficients are the existing exact, commutative Expr values; their
/// domain conditions are preserved during coefficient arithmetic. Like words
/// are collected in a BTreeMap, and no generator letters are reordered.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FreeAssociativePolynomial<Generator> {
    terms: BTreeMap<FreeAssociativeWord<Generator>, Expr>,
}

impl<Generator: Clone + Ord> FreeAssociativePolynomial<Generator> {
    /// Returns the zero polynomial.
    pub fn zero() -> Self {
        Self {
            terms: BTreeMap::new(),
        }
    }

    /// Returns the multiplicative identity, represented by the empty word.
    pub fn one() -> Self {
        Self::scalar(Expr::integer(1))
    }

    /// Embeds an exact scalar coefficient as the coefficient of the empty word.
    ///
    /// An unrestricted exact zero is represented by the empty map. A zero
    /// expression with domain conditions is retained so its definedness is not
    /// lost.
    pub fn scalar(coefficient: Expr) -> Self {
        let mut polynomial = Self::zero();
        if !is_unrestricted_zero(&coefficient) {
            polynomial
                .terms
                .insert(FreeAssociativeWord::new([]), coefficient);
        }
        polynomial
    }

    /// Returns the polynomial consisting of one free generator.
    pub fn generator(generator: Generator) -> Self {
        let mut terms = BTreeMap::new();
        terms.insert(FreeAssociativeWord::new([generator]), Expr::integer(1));
        Self { terms }
    }

    /// Constructs one word with an exact scalar coefficient, using default limits.
    pub fn term(
        word: FreeAssociativeWord<Generator>,
        coefficient: Expr,
    ) -> Result<Self, NoncommutativeError> {
        Self::term_with_limits(word, coefficient, &DEFAULT_NONCOMMUTATIVE_LIMITS)
    }

    /// Constructs one word with an exact scalar coefficient and explicit limits.
    pub fn term_with_limits(
        word: FreeAssociativeWord<Generator>,
        coefficient: Expr,
        limits: &NoncommutativeLimits,
    ) -> Result<Self, NoncommutativeError> {
        Self::from_terms_with_limits([(word, coefficient)], limits)
    }

    /// Constructs a polynomial from terms, using default limits.
    ///
    /// Duplicate words have their coefficients added exactly. The raw number
    /// of supplied terms and the number of retained terms are both bounded.
    pub fn from_terms(
        terms: impl IntoIterator<Item = (FreeAssociativeWord<Generator>, Expr)>,
    ) -> Result<Self, NoncommutativeError> {
        Self::from_terms_with_limits(terms, &DEFAULT_NONCOMMUTATIVE_LIMITS)
    }

    /// Constructs a polynomial from terms with explicit resource limits.
    pub fn from_terms_with_limits(
        terms: impl IntoIterator<Item = (FreeAssociativeWord<Generator>, Expr)>,
        limits: &NoncommutativeLimits,
    ) -> Result<Self, NoncommutativeError> {
        let mut result = Self::zero();
        for (index, (word, coefficient)) in terms.into_iter().enumerate() {
            ensure_within_limit(
                NoncommutativeResource::Terms,
                index.saturating_add(1),
                limits.max_terms,
            )?;
            result.insert_coefficient(word, coefficient, limits)?;
        }
        Ok(result)
    }

    /// Returns the number of retained nonzero-or-domain-restricted words.
    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Returns whether the polynomial is the unrestricted zero polynomial.
    ///
    /// A scalar coefficient whose value is zero but which carries domain
    /// conditions is intentionally not discarded and therefore is not treated
    /// as the unrestricted zero polynomial.
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// Returns the exact coefficient of a word, if retained.
    pub fn coefficient(&self, word: &FreeAssociativeWord<Generator>) -> Option<&Expr> {
        self.terms.get(word)
    }

    /// Iterates over terms in deterministic lexicographic word order.
    pub fn terms(&self) -> impl Iterator<Item = (&FreeAssociativeWord<Generator>, &Expr)> {
        self.terms.iter()
    }

    /// Adds polynomials using the default resource limits.
    pub fn add(&self, other: &Self) -> Result<Self, NoncommutativeError> {
        self.add_with_limits(other, &DEFAULT_NONCOMMUTATIVE_LIMITS)
    }

    /// Adds polynomials with explicit resource limits.
    pub fn add_with_limits(
        &self,
        other: &Self,
        limits: &NoncommutativeLimits,
    ) -> Result<Self, NoncommutativeError> {
        self.validate_limits(limits)?;
        other.validate_limits(limits)?;
        ensure_within_limit(
            NoncommutativeResource::Terms,
            self.terms.len().saturating_add(other.terms.len()),
            limits.max_terms,
        )?;
        let mut result = Self::zero();
        for (word, coefficient) in &self.terms {
            result.insert_coefficient(word.clone(), coefficient.clone(), limits)?;
        }
        for (word, coefficient) in &other.terms {
            result.insert_coefficient(word.clone(), coefficient.clone(), limits)?;
        }
        Ok(result)
    }

    /// Multiplies polynomials by ordered word concatenation using default limits.
    pub fn mul(&self, other: &Self) -> Result<Self, NoncommutativeError> {
        self.mul_with_limits(other, &DEFAULT_NONCOMMUTATIVE_LIMITS)
    }

    /// Multiplies polynomials by ordered word concatenation with explicit limits.
    pub fn mul_with_limits(
        &self,
        other: &Self,
        limits: &NoncommutativeLimits,
    ) -> Result<Self, NoncommutativeError> {
        self.validate_limits(limits)?;
        other.validate_limits(limits)?;
        ensure_within_limit(
            NoncommutativeResource::Terms,
            self.terms.len().saturating_add(other.terms.len()),
            limits.max_terms,
        )?;
        let pair_count = self.terms.len().saturating_mul(other.terms.len());
        ensure_within_limit(
            NoncommutativeResource::MultiplicationPairs,
            pair_count,
            limits.max_multiplication_pairs,
        )?;

        let mut result = Self::zero();
        for (left_word, left_coefficient) in &self.terms {
            for (right_word, right_coefficient) in &other.terms {
                let word_length = left_word.len().saturating_add(right_word.len());
                ensure_within_limit(
                    NoncommutativeResource::WordLength,
                    word_length,
                    limits.max_word_length,
                )?;
                let mut generators = Vec::with_capacity(word_length);
                generators.extend_from_slice(left_word.generators());
                generators.extend_from_slice(right_word.generators());
                let word = FreeAssociativeWord::new(generators);
                let coefficient = Expr::mul([left_coefficient.clone(), right_coefficient.clone()]);
                result.insert_coefficient(word, coefficient, limits)?;
            }
        }
        Ok(result)
    }

    /// Multiplies every coefficient on the left by an exact scalar expression.
    ///
    /// Scalars are central by the supported algebra definition; consequently
    /// this equals Self::scale_right. The scalar's domain conditions are
    /// retained by Expr coefficient multiplication.
    pub fn scale_left(&self, scalar: &Expr) -> Result<Self, NoncommutativeError> {
        self.scale_with_limits(scalar, &DEFAULT_NONCOMMUTATIVE_LIMITS)
    }

    /// Multiplies every coefficient on the right by an exact scalar expression.
    pub fn scale_right(&self, scalar: &Expr) -> Result<Self, NoncommutativeError> {
        self.scale_with_limits(scalar, &DEFAULT_NONCOMMUTATIVE_LIMITS)
    }

    /// Multiplies every coefficient by an exact scalar expression with limits.
    pub fn scale_with_limits(
        &self,
        scalar: &Expr,
        limits: &NoncommutativeLimits,
    ) -> Result<Self, NoncommutativeError> {
        self.validate_limits(limits)?;
        let mut result = Self::zero();
        for (word, coefficient) in &self.terms {
            result.insert_coefficient(
                word.clone(),
                Expr::mul([scalar.clone(), coefficient.clone()]),
                limits,
            )?;
        }
        Ok(result)
    }

    fn validate_limits(&self, limits: &NoncommutativeLimits) -> Result<(), NoncommutativeError> {
        ensure_within_limit(
            NoncommutativeResource::Terms,
            self.terms.len(),
            limits.max_terms,
        )?;
        for word in self.terms.keys() {
            ensure_within_limit(
                NoncommutativeResource::WordLength,
                word.len(),
                limits.max_word_length,
            )?;
        }
        Ok(())
    }

    fn insert_coefficient(
        &mut self,
        word: FreeAssociativeWord<Generator>,
        coefficient: Expr,
        limits: &NoncommutativeLimits,
    ) -> Result<(), NoncommutativeError> {
        ensure_within_limit(
            NoncommutativeResource::WordLength,
            word.len(),
            limits.max_word_length,
        )?;
        if let Some(previous) = self.terms.get(&word) {
            let coefficient = Expr::add([previous.clone(), coefficient]);
            if is_unrestricted_zero(&coefficient) {
                self.terms.remove(&word);
            } else {
                self.terms.insert(word, coefficient);
            }
        } else if !is_unrestricted_zero(&coefficient) {
            ensure_within_limit(
                NoncommutativeResource::Terms,
                self.terms.len().saturating_add(1),
                limits.max_terms,
            )?;
            self.terms.insert(word, coefficient);
        }
        Ok(())
    }
}

fn is_unrestricted_zero(expression: &Expr) -> bool {
    expression.domain_conditions().is_empty()
        && expression
            .as_rational()
            .is_some_and(|coefficient| coefficient.numer().is_zero())
}

fn ensure_within_limit(
    resource: NoncommutativeResource,
    requested: usize,
    maximum: usize,
) -> Result<(), NoncommutativeError> {
    if requested > maximum {
        return Err(NoncommutativeError::ResourceLimitExceeded {
            resource,
            maximum,
            requested,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_traits::Zero;

    use super::*;

    fn word(generators: impl IntoIterator<Item = char>) -> FreeAssociativeWord<char> {
        FreeAssociativeWord::new(generators)
    }

    fn atom(generator: char) -> FreeAssociativePolynomial<char> {
        FreeAssociativePolynomial::generator(generator)
    }

    #[test]
    fn ordered_words_keep_ab_distinct_from_ba_and_expr_mul_remains_commutative() {
        let ab = atom('A').mul(&atom('B')).unwrap();
        let ba = atom('B').mul(&atom('A')).unwrap();
        assert_ne!(ab, ba);
        assert_eq!(ab.terms().next().unwrap().0.generators(), &['A', 'B']);
        assert_eq!(ba.terms().next().unwrap().0.generators(), &['B', 'A']);

        let scalar_ab = Expr::mul([Expr::symbol("A"), Expr::symbol("B")]);
        let scalar_ba = Expr::mul([Expr::symbol("B"), Expr::symbol("A")]);
        assert_eq!(scalar_ab, scalar_ba);
    }

    #[test]
    fn multiplication_is_associative_and_distributes_over_addition() {
        let a = atom('A');
        let b = atom('B');
        let c = atom('C');
        let d = atom('D');

        let sum = a.add(&b).unwrap();
        let left_associated = sum.mul(&c).unwrap().mul(&d).unwrap();
        let right_associated = sum.mul(&c.mul(&d).unwrap()).unwrap();
        assert_eq!(left_associated, right_associated);

        let left = sum.mul(&c.add(&d).unwrap()).unwrap();
        let right = a
            .mul(&c)
            .unwrap()
            .add(&a.mul(&d).unwrap())
            .unwrap()
            .add(&b.mul(&c).unwrap())
            .unwrap()
            .add(&b.mul(&d).unwrap())
            .unwrap();
        assert_eq!(left, right);
    }

    #[test]
    fn scalar_action_is_exact_central_and_collects_coefficients() {
        let a = atom('A');
        let b = atom('B');
        let scalar = Expr::integer(2);
        assert_eq!(
            a.scale_left(&scalar).unwrap(),
            a.scale_right(&scalar).unwrap()
        );
        assert_eq!(
            a.scale_left(&scalar).unwrap().mul(&b).unwrap(),
            a.mul(&b).unwrap().scale_right(&scalar).unwrap()
        );
        let exact_product = a
            .scale_left(&Expr::integer(2))
            .unwrap()
            .mul(&b.scale_right(&Expr::integer(3)).unwrap())
            .unwrap();
        assert_eq!(
            exact_product.coefficient(&word(['A', 'B'])),
            Some(&Expr::integer(6))
        );

        let combined = a
            .scale_left(&Expr::integer(2))
            .unwrap()
            .add(&a.scale_right(&Expr::integer(3)).unwrap())
            .unwrap();
        assert_eq!(combined.coefficient(&word(['A'])), Some(&Expr::integer(5)));
    }

    #[test]
    fn term_order_is_deterministic_and_lexicographic() {
        let terms = [
            (word(['B']), Expr::integer(1)),
            (word(['A', 'B']), Expr::integer(1)),
            (word(['A']), Expr::integer(1)),
            (word(['A', 'A']), Expr::integer(1)),
        ];
        let forward = FreeAssociativePolynomial::from_terms(terms.clone()).unwrap();
        let backward = FreeAssociativePolynomial::from_terms(terms.into_iter().rev()).unwrap();
        assert_eq!(forward, backward);
        let ordered = forward
            .terms()
            .map(|(word, _)| word.generators().to_vec())
            .collect::<Vec<_>>();
        assert_eq!(
            ordered,
            vec![vec!['A'], vec!['A', 'A'], vec!['A', 'B'], vec!['B']]
        );
    }

    #[test]
    fn scalar_domain_conditions_survive_zero_coefficient_collection() {
        let x = Expr::symbol("x");
        let inverse = Expr::pow(x, BigInt::from(-1)).unwrap();
        let restricted_zero = Expr::mul([Expr::integer(0), inverse]);
        assert!(
            restricted_zero
                .as_rational()
                .is_some_and(|value| value.numer().is_zero())
        );
        assert!(!restricted_zero.domain_conditions().is_empty());

        let polynomial = FreeAssociativePolynomial::term(word(['A']), restricted_zero).unwrap();
        assert!(!polynomial.is_zero());
        let coefficient = polynomial.coefficient(&word(['A'])).unwrap();
        assert!(!coefficient.domain_conditions().is_empty());
    }

    #[test]
    fn configured_limits_bound_terms_words_and_multiplication_pairs() {
        let terms_limit = NoncommutativeLimits {
            max_terms: 1,
            ..NoncommutativeLimits::default()
        };
        let too_many_terms = FreeAssociativePolynomial::from_terms_with_limits(
            [
                (word([]), Expr::integer(1)),
                (word(['A']), Expr::integer(1)),
            ],
            &terms_limit,
        );
        assert!(matches!(
            too_many_terms,
            Err(NoncommutativeError::ResourceLimitExceeded {
                resource: NoncommutativeResource::Terms,
                ..
            })
        ));

        let duplicate = atom('A');
        assert!(matches!(
            duplicate.add_with_limits(&duplicate, &terms_limit),
            Err(NoncommutativeError::ResourceLimitExceeded {
                resource: NoncommutativeResource::Terms,
                ..
            })
        ));

        let sum = atom('A').add(&atom('B')).unwrap();
        let product_limit = NoncommutativeLimits {
            max_multiplication_pairs: 3,
            ..NoncommutativeLimits::default()
        };
        assert!(matches!(
            sum.mul_with_limits(&sum, &product_limit),
            Err(NoncommutativeError::ResourceLimitExceeded {
                resource: NoncommutativeResource::MultiplicationPairs,
                ..
            })
        ));

        let word_limit = NoncommutativeLimits {
            max_word_length: 1,
            ..NoncommutativeLimits::default()
        };
        assert!(matches!(
            atom('A').mul_with_limits(&atom('B'), &word_limit),
            Err(NoncommutativeError::ResourceLimitExceeded {
                resource: NoncommutativeResource::WordLength,
                ..
            })
        ));
    }
}
