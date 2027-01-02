//! Exact Goncharov hyperlogarithm algebra over rational-function coefficients.
//!
//! A word `w = (a_1, ..., a_n)` denotes the iterated integral
//!
//! ```text
//! G(w; z) = integral_0^z dt_1 / (t_1 - a_1) G((a_2, ..., a_n); t_1),
//! ```
//!
//! with `G(() ; z) = 1` and the standard regularization
//! `G((0, ..., 0); z) = log(z)^n / n!`. This is the leading-first convention:
//! `G((0, 1); z) = -Li_2(z)` and `G((0, 0, 1); z) = -Li_3(z)`.
//!
//! Coefficients are exact rational functions over Q, canonicalized through
//! [`symrs_algebra::RationalFunction`] and surfaced as [`Expr`]. Formal output
//! whose classical form is not one of the recognized patterns is emitted as
//! `G(a_1, ..., a_n, z)`, which is also the encoding consumed by the
//! hyperlogarithm integrator.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{RationalFunction, RationalFunctionError};
use symrs_core::{ExactConstant, Expr, ExprError, ExprView, Symbol};
use thiserror::Error;

/// Errors from exact hyperlogarithm algebra.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum HyperlogError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// A coefficient or letter is outside Q(x_1, ..., x_m).
    #[error("hyperlogarithm coefficient is not an exact rational function: {0}")]
    NonRationalCoefficient(String),
    /// Differentiation refused a letter that depends on the endpoint variable.
    #[error("hyperlogarithm letter depends on the derivative variable {variable:?}")]
    ArgumentDependentLetter { variable: Symbol },
    /// Argument normalization only accepts a nonzero rational multiple of a symbol.
    #[error("argument {argument} is not a nonzero rational multiple of symbol {variable:?}")]
    UnnormalizedArgument { argument: Expr, variable: Symbol },
    /// Rescaling a word ending in the letter zero is refused because
    /// `G((0); c*x) = log(c) + G((0); x)` carries a logarithmic shift.
    #[error("cannot rescale argument {argument} of a word ending in zero")]
    TrailingZeroScaling { argument: Expr },
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
}

/// A word of hyperlogarithm letters, ordered from the outermost integration.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct HyperlogWord {
    letters: Vec<Expr>,
}

impl HyperlogWord {
    /// Builds a word from its letters, outermost first.
    pub fn new(letters: impl IntoIterator<Item = Expr>) -> Self {
        Self {
            letters: letters.into_iter().collect(),
        }
    }

    /// Returns the letters, outermost first.
    pub fn letters(&self) -> &[Expr] {
        &self.letters
    }

    /// Returns the number of letters.
    pub fn weight(&self) -> usize {
        self.letters.len()
    }

    /// Returns whether this is the empty word.
    pub fn is_empty(&self) -> bool {
        self.letters.is_empty()
    }

    /// Iterates over all interleavings of two words.
    ///
    /// Each interleaving position sequence contributes one item; when letters
    /// coincide, distinct interleavings may yield equal words, and both items
    /// are kept. The product has `binomial(m + n, m)` items.
    pub fn shuffle<'a>(&'a self, other: &'a Self) -> Shuffle<'a> {
        Shuffle::new(&self.letters, &other.letters)
    }

    /// Decomposes this word for the trailing-zero limit.
    ///
    /// Returns terms `(i, v, c)` with `v` not ending in the letter zero and
    ///
    /// ```text
    /// H(w; z) = sum c * log(z)^i / i! * H(v; z).
    /// ```
    ///
    /// The decomposition is the shuffle regularization at the letter zero.
    pub fn regularize(&self) -> Vec<RegularizedTerm> {
        let trailing = self
            .letters
            .iter()
            .rev()
            .take_while(|letter| is_integer(letter, 0))
            .count();
        if trailing == 0 {
            return vec![RegularizedTerm::new(0, self.clone(), Expr::integer(1))];
        }
        let prefix = &self.letters[..self.letters.len() - trailing];
        if prefix.is_empty() {
            return vec![RegularizedTerm::new(
                trailing,
                HyperlogWord::new([]),
                Expr::integer(1),
            )];
        }

        let mut folded = BTreeMap::<(usize, HyperlogWord), i64>::new();
        let inner = HyperlogWord::new(prefix[..prefix.len() - 1].iter().cloned());
        let last = prefix[prefix.len() - 1].clone();
        for moved in 0..=trailing {
            let zeros = HyperlogWord::new((0..moved).map(|_| Expr::integer(0)));
            let sign = if moved % 2 == 0 { 1 } else { -1 };
            for shuffled in inner.shuffle(&zeros) {
                let mut letters = shuffled.letters().to_vec();
                letters.push(last.clone());
                *folded
                    .entry((trailing - moved, HyperlogWord::new(letters)))
                    .or_insert(0) += sign;
            }
        }
        folded
            .into_iter()
            .filter(|(_, coefficient)| *coefficient != 0)
            .map(|((log_power, word), coefficient)| {
                RegularizedTerm::new(log_power, word, Expr::integer(coefficient))
            })
            .collect()
    }

    /// Rescales `G(w; c*x)` to `G(w/c; x)` when `w` does not end in zero.
    ///
    /// `argument` must be `variable` itself or a product with exactly one
    /// factor equal to `variable`; every other factor must be free of
    /// `variable` and is treated as the multiplier `c`. Nontrivial scaling
    /// of a word ending in the letter zero is refused because the change of
    /// variables leaves an additive `log(c)` term; identity scaling stays exact.
    pub fn normalize_argument(
        &self,
        argument: &Expr,
        variable: &Symbol,
    ) -> Result<(Self, Expr), HyperlogError> {
        let variable_expression = Expr::symbol(variable.name());
        let multiplier = if argument == &variable_expression {
            Expr::integer(1)
        } else {
            let ExprView::Mul(factors) = argument.view() else {
                return Err(unnormalized(argument, variable));
            };
            let mut multiplier = Vec::new();
            let mut found_variable = false;
            for factor in factors {
                if factor == &variable_expression {
                    found_variable = true;
                } else if factor.contains_symbol(variable) {
                    return Err(unnormalized(argument, variable));
                } else {
                    multiplier.push(factor.clone());
                }
            }
            if !found_variable {
                return Err(unnormalized(argument, variable));
            }
            Expr::mul(multiplier)
        };
        let divisor = RationalFunction::from_expr_algebraic(&multiplier)
            .map_err(|_| unnormalized(argument, variable))?;
        Ok((
            self.divide_letters(&divisor, argument)?,
            variable_expression,
        ))
    }

    /// Rescales `G(w; z)` to `G(w/z; 1)` along the corresponding scaled contour.
    /// The endpoint must be a nonzero rational function, and nontrivial scaling
    /// requires that the word does not end in zero.
    pub fn normalize_to_one(&self, argument: &Expr) -> Result<Self, HyperlogError> {
        self.divide_letters(&RationalFunction::from_expr_algebraic(argument)?, argument)
    }

    /// Differentiates the hyperlogarithm in its endpoint symbol.
    ///
    /// All letters must be free of `variable`; otherwise the derivative of a
    /// letter would contribute terms that are not represented by this word.
    pub fn derivative(&self, variable: &Symbol) -> Result<HyperlogExpr, HyperlogError> {
        symrs_core::check_cancelled()?;
        self.require_constant_letters(variable)?;
        let Some((head, tail)) = self.letters.split_first() else {
            return Ok(HyperlogExpr::new());
        };
        let mut result = HyperlogExpr::new();
        result.add_term(
            HyperlogWord::new(tail.iter().cloned()),
            inverse_linear(head, variable)?,
        )?;
        Ok(result)
    }

    /// Converts the word to a classical expression when a pattern is recognized.
    ///
    /// Recognized forms are the empty word, constant-letter powers (logarithms),
    /// `G((0, ..., 0, a); z) = -Li_n(z/a)` for nonzero `a`, with its zeta
    /// value at `z = a`, and `G((1, 0); z) = zeta(2) - Li_2(1 - z)`. Other words return the
    /// formal expression `G(letters..., argument)`.
    pub fn to_expr(&self, argument: &Expr) -> Expr {
        if self.letters.is_empty() {
            return Expr::integer(1);
        }
        if self.letters.iter().all(|letter| letter == &self.letters[0])
            && let Some(value) =
                constant_letter_power(&self.letters[0], self.letters.len(), argument)
        {
            return value;
        }
        if let Some(value) = polylog_pattern(&self.letters, argument) {
            return value;
        }
        self.to_formal_expr(argument)
    }

    /// Preserves the word in `G(letters..., endpoint)` form for further integration.
    pub fn to_formal_expr(&self, argument: &Expr) -> Expr {
        if self.is_empty() {
            return Expr::integer(1);
        }
        Expr::apply(
            "G",
            self.letters
                .iter()
                .cloned()
                .chain(std::iter::once(argument.clone())),
        )
    }

    fn divide_letters(
        &self,
        divisor: &RationalFunction,
        argument: &Expr,
    ) -> Result<Self, HyperlogError> {
        let scale = divisor.reciprocal()?;
        if scale.is_one() {
            return Ok(self.clone());
        }
        if self
            .letters
            .last()
            .is_some_and(|letter| is_integer(letter, 0))
        {
            return Err(HyperlogError::TrailingZeroScaling {
                argument: argument.clone(),
            });
        }
        let letters = self
            .letters
            .iter()
            .map(|letter| {
                RationalFunction::from_expr_algebraic(letter)?
                    .mul(&scale)?
                    .to_expr()
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::new(letters))
    }

    fn require_constant_letters(&self, variable: &Symbol) -> Result<(), HyperlogError> {
        if self
            .letters
            .iter()
            .any(|letter| letter.contains_symbol(variable))
        {
            return Err(HyperlogError::ArgumentDependentLetter {
                variable: variable.clone(),
            });
        }
        Ok(())
    }
}

/// An exact linear combination of hyperlogarithm words.
#[derive(Clone, Debug, Default)]
pub struct HyperlogExpr {
    terms: BTreeMap<HyperlogWord, Coefficient>,
}

impl HyperlogExpr {
    /// Builds the empty linear combination.
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds the single term `1 * G(word; z)`.
    pub fn from_word(word: HyperlogWord) -> Self {
        Self {
            terms: BTreeMap::from([(word, Coefficient::one())]),
        }
    }

    /// Adds `coefficient * G(word; z)`, canonicalizing the coefficient.
    pub fn add_term(
        &mut self,
        word: HyperlogWord,
        coefficient: Expr,
    ) -> Result<&mut Self, HyperlogError> {
        self.add_coefficient(word, Coefficient::new(coefficient)?)
    }

    /// Subtracts matching coefficients, dropping words that cancel exactly.
    pub fn sub(&self, other: &Self) -> Result<Self, HyperlogError> {
        self.clone() - other
    }

    /// Returns the additive inverse in canonical rational-function form.
    pub fn neg(&self) -> Result<Self, HyperlogError> {
        -self.clone()
    }

    /// Shuffles two linear combinations.
    pub fn shuffle(&self, other: &Self) -> Result<Self, HyperlogError> {
        let mut result = Self::new();
        for (left_word, left_coefficient) in &self.terms {
            for (right_word, right_coefficient) in &other.terms {
                let coefficient = left_coefficient.mul(right_coefficient)?;
                for word in left_word.shuffle(right_word) {
                    symrs_core::check_cancelled()?;
                    result.add_coefficient(word, coefficient.clone())?;
                }
            }
        }
        Ok(result)
    }

    /// Differentiates term by term in the endpoint symbol.
    pub fn derivative(&self, variable: &Symbol) -> Result<Self, HyperlogError> {
        let mut result = Self::new();
        for (word, coefficient) in &self.terms {
            symrs_core::check_cancelled()?;
            if let Some(derivative) = coefficient.differentiate(variable)? {
                result.add_coefficient(word.clone(), derivative)?;
            }
            if let Some((head, tail)) = word.letters.split_first() {
                word.require_constant_letters(variable)?;
                let factor = Coefficient::new(inverse_linear(head, variable)?)?;
                result.add_coefficient(
                    HyperlogWord::new(tail.iter().cloned()),
                    coefficient.mul(&factor)?,
                )?;
            }
        }
        Ok(result)
    }

    /// Converts every word to its classical or formal expression.
    pub fn to_expr(&self, argument: &Expr) -> Expr {
        Expr::add(self.terms.iter().map(|(word, coefficient)| {
            Expr::mul([coefficient.expression.clone(), word.to_expr(argument)])
        }))
    }

    /// Converts the combination to exact coefficients times formal `G` words.
    pub fn to_formal_expr(&self, argument: &Expr) -> Expr {
        Expr::add(self.terms().map(|(word, coefficient)| {
            Expr::mul([coefficient.clone(), word.to_formal_expr(argument)])
        }))
    }

    /// Iterates over `(word, coefficient)` pairs in canonical word order.
    pub fn terms(&self) -> impl Iterator<Item = (&HyperlogWord, &Expr)> + '_ {
        self.terms
            .iter()
            .map(|(word, coefficient)| (word, &coefficient.expression))
    }

    fn add_coefficient(
        &mut self,
        word: HyperlogWord,
        coefficient: Coefficient,
    ) -> Result<&mut Self, HyperlogError> {
        use std::collections::btree_map::Entry;
        if coefficient.is_zero() {
            return Ok(self);
        }
        match self.terms.entry(word) {
            Entry::Vacant(entry) => {
                entry.insert(coefficient);
            }
            Entry::Occupied(mut entry) => {
                let sum = entry.get().add(&coefficient)?;
                if sum.is_zero() {
                    entry.remove();
                } else {
                    entry.insert(sum);
                }
            }
        }
        Ok(self)
    }
}

impl std::ops::Sub<&Self> for HyperlogExpr {
    type Output = Result<Self, HyperlogError>;

    fn sub(mut self, rhs: &Self) -> Self::Output {
        for (word, coefficient) in &rhs.terms {
            symrs_core::check_cancelled()?;
            self.add_coefficient(word.clone(), coefficient.neg()?)?;
        }
        Ok(self)
    }
}

impl std::ops::Sub for HyperlogExpr {
    type Output = Result<Self, HyperlogError>;

    fn sub(self, rhs: Self) -> Self::Output {
        self - &rhs
    }
}

impl std::ops::Sub for &HyperlogExpr {
    type Output = Result<HyperlogExpr, HyperlogError>;

    fn sub(self, rhs: Self) -> Self::Output {
        HyperlogExpr::sub(self, rhs)
    }
}

impl std::ops::Neg for HyperlogExpr {
    type Output = Result<Self, HyperlogError>;

    fn neg(mut self) -> Self::Output {
        for coefficient in self.terms.values_mut() {
            symrs_core::check_cancelled()?;
            *coefficient = coefficient.neg()?;
        }
        Ok(self)
    }
}

impl std::ops::Neg for &HyperlogExpr {
    type Output = Result<HyperlogExpr, HyperlogError>;

    fn neg(self) -> Self::Output {
        HyperlogExpr::neg(self)
    }
}

/// One term of a trailing-zero decomposition.
///
/// The represented function is `c * log(z)^i / i! * H(word; z)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegularizedTerm {
    log_power: usize,
    word: HyperlogWord,
    coefficient: Expr,
}

impl RegularizedTerm {
    fn new(log_power: usize, word: HyperlogWord, coefficient: Expr) -> Self {
        Self {
            log_power,
            word,
            coefficient,
        }
    }

    /// Returns the power of `log(argument)` multiplying the word.
    pub fn log_power(&self) -> usize {
        self.log_power
    }

    /// Returns the word, which never ends in a zero letter.
    pub fn word(&self) -> &HyperlogWord {
        &self.word
    }

    /// Returns the rational coefficient.
    pub fn coefficient(&self) -> &Expr {
        &self.coefficient
    }

    /// Converts this term to an expression at `argument`.
    pub fn to_expr(&self, argument: &Expr) -> Expr {
        let mut coefficient = self.coefficient.clone();
        for _ in 0..self.log_power {
            coefficient *= Expr::apply("Log", [argument.clone()]);
        }
        let factorial = Expr::from_normalized_rational(BigRational::new(
            BigInt::one(),
            factorial(self.log_power),
        ));
        Expr::mul([coefficient, factorial, self.word.to_expr(argument)])
    }
}

/// Lazy interleaving iterator returned by [`HyperlogWord::shuffle`].
#[derive(Clone, Debug)]
pub struct Shuffle<'a> {
    left: &'a [Expr],
    right: &'a [Expr],
    positions: Vec<usize>,
    exhausted: bool,
}

impl<'a> Shuffle<'a> {
    fn new(left: &'a [Expr], right: &'a [Expr]) -> Self {
        Self {
            left,
            right,
            positions: (0..left.len()).collect(),
            exhausted: false,
        }
    }
}

impl Iterator for Shuffle<'_> {
    type Item = HyperlogWord;

    fn next(&mut self) -> Option<Self::Item> {
        if self.exhausted {
            return None;
        }
        let mut word = Vec::with_capacity(self.left.len() + self.right.len());
        let mut left = 0;
        let mut right = 0;
        for position in 0..self.left.len() + self.right.len() {
            if self.positions.get(left) == Some(&position) {
                word.push(self.left[left].clone());
                left += 1;
            } else {
                word.push(self.right[right].clone());
                right += 1;
            }
        }
        if !advance_positions(&mut self.positions, self.left.len() + self.right.len()) {
            self.exhausted = true;
        }
        Some(HyperlogWord::new(word))
    }
}

#[derive(Clone, Debug)]
struct Coefficient {
    value: RationalFunction,
    expression: Expr,
}

impl Coefficient {
    fn new(expression: Expr) -> Result<Self, HyperlogError> {
        let value = RationalFunction::from_expr_algebraic(&expression)
            .map_err(|_| HyperlogError::NonRationalCoefficient(expression.to_string()))?;
        Self::from_value(value)
    }

    fn from_value(value: RationalFunction) -> Result<Self, HyperlogError> {
        let expression = value.to_expr()?;
        Ok(Self { value, expression })
    }

    fn one() -> Self {
        Self {
            value: RationalFunction::one(),
            expression: Expr::integer(1),
        }
    }

    fn is_zero(&self) -> bool {
        self.value.is_zero()
    }

    fn add(&self, other: &Self) -> Result<Self, HyperlogError> {
        Self::from_value(self.value.add(&other.value)?)
    }

    fn neg(&self) -> Result<Self, HyperlogError> {
        Self::from_value(self.value.neg())
    }

    fn mul(&self, other: &Self) -> Result<Self, HyperlogError> {
        Self::from_value(self.value.mul(&other.value)?)
    }

    fn differentiate(&self, variable: &Symbol) -> Result<Option<Self>, HyperlogError> {
        if !self.expression.contains_symbol(variable) {
            return Ok(None);
        }
        let derivative = differentiate_rational(&self.expression, variable)
            .ok_or_else(|| HyperlogError::NonRationalCoefficient(self.expression.to_string()))?;
        Ok(Some(Self::new(derivative)?))
    }
}

fn unnormalized(argument: &Expr, variable: &Symbol) -> HyperlogError {
    HyperlogError::UnnormalizedArgument {
        argument: argument.clone(),
        variable: variable.clone(),
    }
}

fn is_integer(expression: &Expr, value: i64) -> bool {
    expression
        .as_rational()
        .is_some_and(|rational| rational == &BigRational::from_integer(BigInt::from(value)))
}

fn is_zero_expression(expression: &Expr) -> bool {
    expression.as_rational().is_some_and(BigRational::is_zero)
}

fn negate(expression: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression])
}

fn polylog(order: usize, argument: Expr) -> Expr {
    if matches!(order, 2 | 3) && is_integer(&argument, -1) {
        let multiplier = if order == 2 { (-1, 2) } else { (-3, 4) };
        return Expr::mul([
            Expr::rational(multiplier.0, multiplier.1).expect("nonzero constant denominator"),
            zeta_value(order),
        ]);
    }
    if matches!(order, 2 | 3)
        && argument
            .as_rational()
            .is_some_and(|value| value.numer().is_one() && value.denom() == &BigInt::from(2))
    {
        let log_two = Expr::apply("Log", [Expr::integer(2)]);
        let zeta_two = zeta_value(2);
        let half = Expr::rational(1, 2).expect("nonzero constant denominator");
        if order == 2 {
            return Expr::mul([
                half,
                Expr::add([zeta_two, negate(Expr::mul([log_two.clone(), log_two]))]),
            ]);
        }
        return Expr::add([
            Expr::mul([
                Expr::rational(7, 8).expect("nonzero constant denominator"),
                zeta_value(3),
            ]),
            negate(Expr::mul([half, zeta_two, log_two.clone()])),
            Expr::mul([
                Expr::rational(1, 6).expect("nonzero constant denominator"),
                log_two.clone(),
                log_two.clone(),
                log_two,
            ]),
        ]);
    }
    Expr::apply("PolyLog", [Expr::integer(order as i64), argument])
}

fn zeta_value(order: usize) -> Expr {
    if order == 2 {
        let pi_squared = Expr::pow(Expr::exact_constant(ExactConstant::Pi), 2)
            .expect("the exact constant Pi is never zero");
        return Expr::mul([
            Expr::from_normalized_rational(BigRational::new(BigInt::one(), BigInt::from(6))),
            pi_squared,
        ]);
    }
    Expr::apply("Zeta", [Expr::integer(order as i64)])
}

fn constant_letter_power(letter: &Expr, weight: usize, argument: &Expr) -> Option<Expr> {
    if is_zero_expression(argument) {
        return if is_integer(letter, 0) {
            None
        } else {
            Some(Expr::integer(0))
        };
    }
    let base = if is_integer(letter, 0) {
        if is_integer(argument, 1) {
            return Some(Expr::integer(0));
        }
        Expr::apply("Log", [argument.clone()])
    } else {
        log_ratio(letter, argument)?
    };
    let mut numerator = Expr::integer(1);
    for _ in 0..weight {
        numerator *= &base;
    }
    Some(Expr::mul([
        numerator,
        Expr::from_normalized_rational(BigRational::new(BigInt::one(), factorial(weight))),
    ]))
}

fn polylog_pattern(letters: &[Expr], argument: &Expr) -> Option<Expr> {
    if is_integer(argument, 1)
        && let [first, second, third] = letters
    {
        let zeros = [first, second, third].map(|letter| is_integer(letter, 0));
        let ones = [first, second, third].map(|letter| is_integer(letter, 1));
        let coefficient = match (zeros, ones) {
            ([false, true, true], [true, false, false]) => -1,
            ([true, false, true], [false, true, false]) => 2,
            ([true, false, false], [false, true, true]) => 1,
            _ => 0,
        };
        if coefficient != 0 {
            // Tangential shuffle with G(0;1)=0 and path reversal t ↦ 1−t.
            return Some(Expr::mul([Expr::integer(coefficient), zeta_value(3)]));
        }
    }
    if letters.len() == 2 && is_integer(&letters[0], 1) && is_integer(&letters[1], 0) {
        if is_zero_expression(argument) {
            return Some(Expr::integer(0));
        }
        let zeta_two = zeta_value(2);
        if is_integer(argument, 1) {
            return Some(zeta_two);
        }
        let one_minus_argument = Expr::add([Expr::integer(1), negate(argument.clone())]);
        return Some(Expr::add([
            zeta_two,
            negate(polylog(2, one_minus_argument)),
        ]));
    }

    let (last, zeros) = letters.split_last()?;
    if zeros.is_empty() || !zeros.iter().all(|letter| is_integer(letter, 0)) {
        return None;
    }
    let letter = RationalFunction::from_expr_algebraic(last).ok()?;
    if letter.is_zero() {
        return None;
    }
    let argument = RationalFunction::from_expr_algebraic(argument).ok()?;
    let ratio = argument.div(&letter).ok()?;
    if ratio.is_zero() {
        return Some(Expr::integer(0));
    }
    if ratio.is_one() {
        return Some(negate(zeta_value(letters.len())));
    }
    Some(negate(polylog(letters.len(), ratio.to_expr().ok()?)))
}

fn log_ratio(letter: &Expr, argument: &Expr) -> Option<Expr> {
    let letter = RationalFunction::from_expr_algebraic(letter).ok()?;
    let argument = RationalFunction::from_expr_algebraic(argument).ok()?;
    let ratio = argument.div(&letter).ok()?;
    let logarithm = RationalFunction::one().sub(&ratio).ok()?;
    Some(Expr::apply("Log", [logarithm.to_expr().ok()?]))
}

fn inverse_linear(head: &Expr, variable: &Symbol) -> Result<Expr, HyperlogError> {
    let endpoint = Expr::symbol(variable.name());
    let denominator = Expr::add([endpoint, Expr::mul([Expr::integer(-1), head.clone()])]);
    Ok(Expr::pow(denominator, -1)?)
}

fn factorial(value: usize) -> BigInt {
    let mut result = BigInt::one();
    for factor in 2..=value {
        result *= BigInt::from(factor);
    }
    result
}

fn advance_positions(positions: &mut [usize], total: usize) -> bool {
    let count = positions.len();
    if count == 0 {
        return false;
    }
    for index in (0..count).rev() {
        if positions[index] < total - (count - index) {
            positions[index] += 1;
            for following in index + 1..count {
                positions[following] = positions[following - 1] + 1;
            }
            return true;
        }
    }
    false
}

fn differentiate_rational(expression: &Expr, variable: &Symbol) -> Option<Expr> {
    match expression.view() {
        ExprView::Rational(_) => Some(Expr::integer(0)),
        ExprView::Symbol(symbol) => Some(if symbol == variable {
            Expr::integer(1)
        } else {
            Expr::integer(0)
        }),
        ExprView::Add(terms) => {
            let derivatives = terms
                .iter()
                .map(|term| differentiate_rational(term, variable))
                .collect::<Option<Vec<_>>>()?;
            Some(Expr::add(derivatives))
        }
        ExprView::Mul(factors) => {
            let mut derivatives = Vec::new();
            for (index, factor) in factors.iter().enumerate() {
                let derivative = differentiate_rational(factor, variable)?;
                if is_zero_expression(&derivative) {
                    continue;
                }
                let remainder = factors
                    .iter()
                    .enumerate()
                    .filter(|(other, _)| *other != index)
                    .map(|(_, factor)| factor.clone());
                derivatives.push(Expr::mul(std::iter::once(derivative).chain(remainder)));
            }
            Some(Expr::add(derivatives))
        }
        ExprView::Pow { base, exponent } => {
            if exponent.is_zero() {
                return Some(Expr::integer(0));
            }
            let derivative = differentiate_rational(base, variable)?;
            if is_zero_expression(&derivative) {
                return Some(Expr::integer(0));
            }
            let lower = if exponent.is_one() {
                Expr::integer(1)
            } else {
                Expr::pow(base.clone(), exponent.clone() - BigInt::one()).ok()?
            };
            Some(Expr::mul([
                Expr::from_normalized_rational(BigRational::from_integer(exponent.clone())),
                lower,
                derivative,
            ]))
        }
        ExprView::RationalPow { .. } | ExprView::Function { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::BTreeMap;

    use num_traits::ToPrimitive;

    fn integer(value: i64) -> Expr {
        Expr::integer(value)
    }

    fn word(letters: &[i64]) -> HyperlogWord {
        HyperlogWord::new(letters.iter().map(|letter| integer(*letter)))
    }

    fn symbol(name: &str) -> Expr {
        Expr::symbol(name)
    }

    #[test]
    fn word_preserves_letters_and_weight() {
        let letters = vec![integer(0), integer(1), symbol("a")];
        let value = HyperlogWord::new(letters.clone());
        assert_eq!(value.letters(), letters.as_slice());
        assert_eq!(value.weight(), 3);
        assert!(!value.is_empty());
        assert!(HyperlogWord::new([]).is_empty());
    }

    #[test]
    fn shuffle_enumerates_interleavings() {
        let left = word(&[1]);
        let right = word(&[0]);
        let shuffled = left.shuffle(&right).collect::<Vec<_>>();
        assert_eq!(shuffled.len(), 2);
        assert!(shuffled.contains(&word(&[0, 1])));
        assert!(shuffled.contains(&word(&[1, 0])));
    }

    #[test]
    fn shuffle_keeps_multiplicity_of_equal_letters() {
        let mut product = HyperlogExpr::from_word(word(&[0]))
            .shuffle(&HyperlogExpr::from_word(word(&[0])))
            .expect("shuffle");
        assert_eq!(product.terms().count(), 1);
        let (shuffled, coefficient) = product.terms().next().expect("term");
        assert_eq!(shuffled, &word(&[0, 0]));
        assert_eq!(coefficient, &integer(2));
        let shuffled = HyperlogExpr::from_word(word(&[1]))
            .shuffle(&HyperlogExpr::from_word(word(&[1])))
            .expect("shuffle");
        assert_eq!(shuffled.terms().count(), 1);
        assert_eq!(shuffled.terms().next().expect("term").1, &integer(2));
        product = HyperlogExpr::new();
        assert!(product.terms().next().is_none());
    }

    #[test]
    fn shuffle_with_empty_word_is_identity() {
        let shuffled = word(&[1, 2])
            .shuffle(&HyperlogWord::new([]))
            .collect::<Vec<_>>();
        assert_eq!(shuffled, vec![word(&[1, 2])]);
    }

    #[test]
    fn coefficients_are_canonical_rational_functions() {
        let mut expression = HyperlogExpr::new();
        expression
            .add_term(word(&[1]), symbol("x"))
            .expect("rational coefficient")
            .add_term(word(&[1]), negate(symbol("x")))
            .expect("rational coefficient");
        assert!(expression.terms().next().is_none());
        let error = expression.add_term(word(&[1]), Expr::apply("Log", [symbol("x")]));
        assert!(matches!(
            error,
            Err(HyperlogError::NonRationalCoefficient(_))
        ));
    }

    #[test]
    fn subtraction_combines_matching_words_and_drops_zero_terms() -> Result<(), HyperlogError> {
        let mut left = HyperlogExpr::from_word(word(&[0]));
        left.add_term(word(&[1]), integer(3))?;
        let mut right = HyperlogExpr::from_word(word(&[0]));
        right
            .add_term(word(&[1]), integer(5))?
            .add_term(word(&[2]), integer(4))?;

        let difference = (&left - &right)?;
        let mut expected = HyperlogExpr::new();
        expected
            .add_term(word(&[1]), integer(-2))?
            .add_term(word(&[2]), integer(-4))?;
        assert!(difference.terms().eq(expected.terms()));
        assert!(left.sub(&left)?.terms().next().is_none());
        assert!((left - right)?.terms().eq(expected.terms()));
        Ok(())
    }

    #[test]
    fn negation_preserves_canonical_rational_coefficients() -> Result<(), HyperlogError> {
        let x = symbol("x");
        let mut expression = HyperlogExpr::new();
        expression.add_term(
            word(&[1]),
            Expr::mul([
                Expr::add([x.clone(), integer(1)]),
                Expr::pow(x.clone(), -1)?,
            ]),
        )?;
        let mut expected = HyperlogExpr::new();
        expected.add_term(
            word(&[1]),
            Expr::mul([
                Expr::add([negate(x.clone()), integer(-1)]),
                Expr::pow(x, -1)?,
            ]),
        )?;

        let negative = (-&expression)?;
        assert!(negative.terms().eq(expected.terms()));
        assert!(expression.neg()?.terms().eq(expected.terms()));
        assert!((-negative)?.terms().eq(expression.terms()));
        assert!((-HyperlogExpr::new())?.terms().next().is_none());
        Ok(())
    }

    #[test]
    fn regularization_moves_zero_letters_to_log_powers() {
        let terms = word(&[1, 0]).regularize();
        assert_eq!(terms.len(), 2);
        assert_eq!(
            (
                terms[0].log_power(),
                terms[0].word(),
                terms[0].coefficient()
            ),
            (0, &word(&[0, 1]), &integer(-1))
        );
        assert_eq!(
            (
                terms[1].log_power(),
                terms[1].word(),
                terms[1].coefficient()
            ),
            (1, &word(&[1]), &integer(1))
        );
        let all_zero = word(&[0, 0]).regularize();
        assert_eq!(all_zero.len(), 1);
        assert_eq!(
            (all_zero[0].log_power(), all_zero[0].word()),
            (2, &HyperlogWord::new([]))
        );
    }

    #[test]
    fn regularization_of_three_letters() {
        let terms = word(&[1, 0, 0]).regularize();
        assert_eq!(terms.len(), 3);
        assert_eq!(
            (
                terms[0].log_power(),
                terms[0].word(),
                terms[0].coefficient()
            ),
            (0, &word(&[0, 0, 1]), &integer(1))
        );
        assert_eq!(
            (
                terms[1].log_power(),
                terms[1].word(),
                terms[1].coefficient()
            ),
            (1, &word(&[0, 1]), &integer(-1))
        );
        assert_eq!(
            (
                terms[2].log_power(),
                terms[2].word(),
                terms[2].coefficient()
            ),
            (2, &word(&[1]), &integer(1))
        );
    }

    #[test]
    fn regularization_expands_back_to_the_word() {
        for letters in [
            &[1, 0][..],
            &[0, 1, 0],
            &[1, 2, 0, 0],
            &[0, 0, 0],
            &[0, 1, 0, 0],
        ] {
            let original = word(letters);
            let mut expanded = BTreeMap::<HyperlogWord, i64>::new();
            for term in original.regularize() {
                let zeros = HyperlogWord::new((0..term.log_power()).map(|_| integer(0)));
                let coefficient = term
                    .coefficient()
                    .as_rational()
                    .and_then(|value| value.to_integer().to_i64())
                    .expect("integer regularization coefficient");
                for shuffled in zeros.shuffle(term.word()) {
                    *expanded.entry(shuffled).or_insert(0) += coefficient;
                }
            }
            expanded.retain(|_, coefficient| *coefficient != 0);
            assert_eq!(expanded, BTreeMap::from([(original, 1)]));
        }
    }

    #[test]
    fn derivative_of_single_letter() {
        let variable = Symbol::new("z");
        let derivative = word(&[1]).derivative(&variable).expect("derivative");
        assert_eq!(derivative.terms().count(), 1);
        let (derived_word, coefficient) = derivative.terms().next().expect("term");
        assert!(derived_word.is_empty());
        let endpoint = symbol("z");
        let denominator = Expr::add([endpoint, integer(-1)]);
        assert_eq!(coefficient, &Expr::pow(denominator, -1).expect("inverse"));
    }

    #[test]
    fn derivative_removes_the_first_letter() {
        let variable = Symbol::new("z");
        let derivative = word(&[1, 2]).derivative(&variable).expect("derivative");
        let (derived_word, _) = derivative.terms().next().expect("term");
        assert_eq!(derived_word, &word(&[2]));
    }

    #[test]
    fn derivative_refuses_argument_dependent_letters() {
        let variable = Symbol::new("z");
        let value = HyperlogWord::new([symbol("z"), integer(1)]);
        assert!(matches!(
            value.derivative(&variable),
            Err(HyperlogError::ArgumentDependentLetter { .. })
        ));
    }

    #[test]
    fn derivative_applies_the_product_rule_to_coefficients() {
        let variable = Symbol::new("z");
        let mut expression = HyperlogExpr::new();
        expression
            .add_term(word(&[1]), symbol("z"))
            .expect("rational coefficient");
        let derivative = expression.derivative(&variable).expect("derivative");
        assert_eq!(derivative.terms().count(), 2);
    }

    #[test]
    fn classical_logarithm_and_polylogs() {
        let argument = symbol("x");
        assert_eq!(HyperlogWord::new([]).to_expr(&argument), integer(1));
        assert_eq!(
            word(&[0]).to_expr(&argument),
            Expr::apply("Log", [argument.clone()])
        );
        assert_eq!(
            word(&[1]).to_expr(&argument),
            Expr::apply("Log", [Expr::add([integer(1), negate(argument.clone())])])
        );
        assert_eq!(
            word(&[0, 1]).to_expr(&argument),
            negate(polylog(2, argument.clone()))
        );
        assert_eq!(
            word(&[0, 0, 1]).to_expr(&argument),
            negate(polylog(3, argument.clone()))
        );
        let scaled = Expr::mul([
            argument.clone(),
            Expr::pow(integer(2), -1).expect("nonzero denominator"),
        ]);
        assert_eq!(word(&[0, 2]).to_expr(&argument), negate(polylog(2, scaled)));
        assert_eq!(word(&[0, 2]).to_expr(&integer(2)), negate(zeta_value(2)));
        assert_eq!(word(&[0, 0]).to_expr(&integer(1)), integer(0));
        assert_eq!(word(&[1]).to_expr(&integer(0)), integer(0));
    }

    #[test]
    fn zeta_values_at_one() {
        let one = integer(1);
        assert_eq!(word(&[0, 1]).to_expr(&one), negate(zeta_value(2)));
        assert_eq!(word(&[0, 0, 1]).to_expr(&one), negate(zeta_value(3)));
        assert_eq!(word(&[1, 0]).to_expr(&one), zeta_value(2));
    }

    #[test]
    fn formal_g_output_preserves_word_order() {
        let argument = symbol("x");
        assert_eq!(
            word(&[0, 1, 0]).to_expr(&argument),
            Expr::apply("G", [integer(0), integer(1), integer(0), argument])
        );
    }

    #[test]
    fn normalized_argument_scales_letters() {
        let variable = Symbol::new("x");
        let argument = Expr::mul([integer(2), symbol("x")]);
        let (normalized, endpoint) = word(&[2, 4])
            .normalize_argument(&argument, &variable)
            .expect("normalization");
        assert_eq!(normalized, word(&[1, 2]));
        assert_eq!(endpoint, symbol("x"));
        assert!(matches!(
            word(&[1]).normalize_argument(&symbol("y"), &variable),
            Err(HyperlogError::UnnormalizedArgument { .. })
        ));
        assert!(matches!(
            word(&[0]).normalize_argument(&argument, &variable),
            Err(HyperlogError::TrailingZeroScaling { .. })
        ));
        let (identity, _) = word(&[0])
            .normalize_argument(&symbol("x"), &variable)
            .expect("identity scaling");
        assert_eq!(identity, word(&[0]));
    }

    #[test]
    fn unit_endpoint_scaling_preserves_the_exact_word() {
        assert_eq!(
            word(&[0, 4]).normalize_to_one(&integer(2)).unwrap(),
            word(&[0, 2])
        );
        assert!(matches!(
            word(&[1, 0]).normalize_to_one(&integer(2)),
            Err(HyperlogError::TrailingZeroScaling { .. })
        ));
        assert!(word(&[1]).normalize_to_one(&integer(0)).is_err());
    }

    #[test]
    fn expression_to_expr_sums_terms() {
        let argument = symbol("x");
        let mut expression = HyperlogExpr::new();
        expression.add_term(word(&[0]), integer(2)).expect("term");
        let expected = Expr::mul([integer(2), Expr::apply("Log", [argument.clone()])]);
        assert_eq!(expression.to_expr(&argument), expected);
    }
}
