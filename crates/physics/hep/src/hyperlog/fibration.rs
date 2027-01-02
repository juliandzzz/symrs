//! Change rationally moving hyperlogarithms to a fixed-letter basis.

use std::collections::{BTreeMap, BTreeSet, HashMap, btree_map::Entry};

use num_traits::Signed;
use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionError};
use symrs_core::{Expr, Symbol};
use thiserror::Error;

use super::algebra::HyperlogWord;
use super::boundary::infinity_value;

use super::rational::{
    Kernel, LeadingMonomial, RationalKernelError, decompose, dlog_edges, integer, leading_at_zero,
    log_factors, logarithmic_differential,
};

/// One summand in the fixed-letter basis at the current variable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FibrationTerm {
    /// Variable-independent multiplicative factors.
    pub constants: Vec<Expr>,
    /// Word evaluated at the current variable, with variable-independent letters.
    pub word: HyperlogWord,
    /// Exact rational multiplier.
    pub coefficient: RationalFunction,
}

/// An obstruction to constructing the Euclidean fibration basis.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FibrationError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Kernel(#[from] RationalKernelError),
    #[error("the normalized letter {0} lies in (0, 1) near the basepoint")]
    InteriorLetter(Expr),
    #[error("a leading letter identically equal to the argument requires endpoint regularization")]
    LeadingEndpointLetter,
    #[error("trailing zero letters require a positive argument germ, not {0}")]
    NonpositiveArgument(Expr),
    #[error("a unit-endpoint sum weight {0} depends on the fibration variable")]
    DependentWeight(Expr),
    #[error("the summed differential coefficient {0} is not logarithmic")]
    NonLogarithmicDifferential(Expr),
}

/// Expresses `G(word; argument)` in fixed-letter words at `variable`.
///
/// The identity is for the germ at `variable -> 0+`, with real rational
/// trajectories and a straight path from 0 to `argument`. On specializing
/// other symbols, all leading coefficients must remain nonzero and the open
/// path must remain free of letters. If the word ends in zero, the argument
/// must be positive for its real logarithm. This does not select a continuation
/// across a pole or decide the chamber of symbolic parameters.
///
/// # Errors
///
/// Rejects known interior letters and leading letters identically equal to
/// the argument. Also fails when rational arithmetic or linear factorization
/// of the logarithmic differentials is unavailable.
pub fn change_fibration_basis(
    word: &HyperlogWord,
    argument: &Expr,
    variable: &Symbol,
) -> Result<Vec<FibrationTerm>, FibrationError> {
    change_fibration_basis_with_alphabet(word, argument, variable, &[])
}

pub(super) fn change_fibration_basis_with_alphabet(
    word: &HyperlogWord,
    argument: &Expr,
    variable: &Symbol,
    alphabet: &[Polynomial],
) -> Result<Vec<FibrationTerm>, FibrationError> {
    symrs_core::check_cancelled()?;
    if word.is_empty() {
        return Ok(into_terms(unit()));
    }
    let endpoint = RationalFunction::from_expr_algebraic(argument)?;
    let letters = rational_letters(word)?;
    if endpoint.is_zero() {
        return if letters.iter().all(RationalFunction::is_zero) {
            Err(FibrationError::NonpositiveArgument(argument.clone()))
        } else {
            Ok(Vec::new())
        };
    }
    let normalized = letters
        .iter()
        .map(|letter| letter.div(&endpoint))
        .collect::<Result<Vec<_>, _>>()?;
    let mut rebaser = Rebaser::new(variable, alphabet);
    rebaser.register(&normalized)?;
    if endpoint.is_one() || !normalized.last().is_some_and(RationalFunction::is_zero) {
        return Ok(into_terms(rebaser.word(&normalized)?.clone()));
    }

    // Removing trailing zeros before scaling keeps the base tangent fixed:
    // only the explicit log(argument) powers change under t = argument * u.
    let log = log_argument(&endpoint, argument, &mut rebaser)?;
    let mut divided_powers = vec![unit()];
    let mut result = Combination::new();
    for term in word_from_rationals(&normalized)?.regularize() {
        let power = term.log_power();
        while divided_powers.len() <= power {
            symrs_core::check_cancelled()?;
            let next = divided_powers.len();
            divided_powers.push(shuffle_product(
                &divided_powers[next - 1],
                &log,
                &integer(next as i64).reciprocal()?,
            )?);
        }
        let term_word = rational_letters(term.word())?;
        let coefficient = RationalFunction::from_expr_algebraic(term.coefficient())?;
        for (basis, coefficient) in shuffle_product(
            rebaser.word(&term_word)?,
            &divided_powers[power],
            &coefficient,
        )? {
            add(&mut result, basis, coefficient)?;
        }
    }
    Ok(into_terms(result))
}

/// Rebases a sum at the fixed endpoint one, without factoring individual dlogs.
/// Coefficients must be variable independent and the same Euclidean germ
/// contract as `change_fibration_basis` applies to the surviving words.
pub(super) fn change_unit_endpoint_sum_basis(
    terms: &[(HyperlogWord, RationalFunction)],
    variable: &Symbol,
    alphabet: &[Polynomial],
) -> Result<Vec<FibrationTerm>, FibrationError> {
    let mut source = BTreeMap::new();
    for (word, weight) in terms {
        symrs_core::check_cancelled()?;
        if weight.is_zero() {
            continue;
        }
        if weight.numerator().variables().contains(variable)
            || weight.denominator().variables().contains(variable)
        {
            return Err(FibrationError::DependentWeight(weight.to_expr()?));
        }
        let canonical = word_from_rationals(&rational_letters(word)?)?;
        add(&mut source, canonical, weight.clone())?;
    }
    let mut rebaser = Rebaser::new(variable, alphabet);
    let mut result = Combination::new();
    let mut differential = BTreeMap::new();
    for (word, weight) in source {
        symrs_core::check_cancelled()?;
        let letters = rational_letters(&word)?;
        rebaser.register(&letters)?;
        for (constants, coefficient) in rebaser.boundary(&letters)? {
            add(
                &mut result,
                (HyperlogWord::new([]), constants),
                coefficient.mul(&weight)?,
            )?;
        }
        for (removed, ratio) in dlog_edges(&letters, &RationalFunction::one())? {
            let coefficient = logarithmic_differential(&ratio, variable)?.mul(&weight)?;
            if coefficient.is_zero() {
                continue;
            }
            let shorter = HyperlogWord::new(
                word.letters()
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| *index != removed)
                    .map(|(_, letter)| letter.clone()),
            );
            add(&mut differential, shorter, coefficient)?;
        }
    }

    // Cancellation can occur both between equal shortened moving words and
    // between distinct moving words with overlapping fixed-basis expansions.
    let mut fixed = Combination::new();
    for (shorter, multiplier) in differential {
        symrs_core::check_cancelled()?;
        for (basis, coefficient) in rebaser.word(&rational_letters(&shorter)?)? {
            add(&mut fixed, basis.clone(), multiplier.mul(coefficient)?)?;
        }
    }
    for ((word, constants), multiplier) in fixed {
        symrs_core::check_cancelled()?;
        for (kernel, coefficient) in decompose(&multiplier, variable, alphabet)? {
            let root = match kernel {
                Kernel::Power(-1) => Expr::integer(0),
                Kernel::Pole { root, order: 1 } => root.to_expr()?,
                _ => {
                    return Err(FibrationError::NonLogarithmicDifferential(
                        multiplier.to_expr()?,
                    ));
                }
            };
            add(
                &mut result,
                (prefixed_word(&word, &root), constants.clone()),
                coefficient,
            )?;
        }
    }
    Ok(into_terms(result))
}

type Constants = BTreeMap<Vec<Expr>, RationalFunction>;
type Combination = BTreeMap<(HyperlogWord, Vec<Expr>), RationalFunction>;
type Divisors = Vec<(Expr, i64)>;

struct Rebaser<'a> {
    variable: &'a Symbol,
    alphabet: &'a [Polynomial],
    germs: HashMap<RationalFunction, LetterGerm>,
    logarithms: HashMap<RationalFunction, Divisors>,
    words: HashMap<Vec<RationalFunction>, Combination>,
}

impl<'a> Rebaser<'a> {
    fn new(variable: &'a Symbol, alphabet: &'a [Polynomial]) -> Self {
        Self {
            variable,
            alphabet,
            germs: HashMap::new(),
            logarithms: HashMap::new(),
            words: HashMap::new(),
        }
    }

    fn register(&mut self, letters: &[RationalFunction]) -> Result<(), FibrationError> {
        if letters.first().is_some_and(RationalFunction::is_one) {
            return Err(FibrationError::LeadingEndpointLetter);
        }
        for letter in letters {
            symrs_core::check_cancelled()?;
            if !self.germs.contains_key(letter) {
                self.germs
                    .insert(letter.clone(), LetterGerm::new(letter, self.variable)?);
            }
        }
        Ok(())
    }

    fn boundary(&self, letters: &[RationalFunction]) -> Result<Constants, FibrationError> {
        let germs = letters
            .iter()
            .map(|letter| &self.germs[letter])
            .collect::<Vec<_>>();
        regularized_boundary(&germs)
    }

    fn word(&mut self, letters: &[RationalFunction]) -> Result<&Combination, FibrationError> {
        if !self.words.contains_key(letters) {
            let terms = self.expand(letters)?;
            self.words.insert(letters.to_vec(), terms);
        }
        Ok(&self.words[letters])
    }

    fn expand(&mut self, letters: &[RationalFunction]) -> Result<Combination, FibrationError> {
        symrs_core::check_cancelled()?;
        let mut result = self
            .boundary(letters)?
            .into_iter()
            .map(|(constants, coefficient)| ((HyperlogWord::new([]), constants), coefficient))
            .collect::<Combination>();
        for (removed, ratio) in dlog_edges(letters, &RationalFunction::one())? {
            let roots = self.divisors(&ratio)?.clone();
            if !roots.is_empty() {
                let mut shorter = letters.to_vec();
                shorter.remove(removed);
                for ((word, constants), coefficient) in self.word(&shorter)? {
                    symrs_core::check_cancelled()?;
                    for (root, order) in &roots {
                        add(
                            &mut result,
                            (prefixed_word(word, root), constants.clone()),
                            coefficient.mul(&integer(*order))?,
                        )?;
                    }
                }
            }
        }
        Ok(result)
    }

    fn divisors(&mut self, ratio: &RationalFunction) -> Result<&Divisors, FibrationError> {
        if !self.logarithms.contains_key(ratio) {
            let mut multiplicities = BTreeMap::new();
            for (root, order) in log_factors(ratio, self.variable, self.alphabet)?.1 {
                *multiplicities.entry(root.to_expr()?).or_default() += order;
            }
            let roots = multiplicities
                .into_iter()
                .filter(|(_, order)| *order != 0)
                .collect();
            self.logarithms.insert(ratio.clone(), roots);
        }
        Ok(&self.logarithms[ratio])
    }
}

fn rational_letters(word: &HyperlogWord) -> Result<Vec<RationalFunction>, RationalFunctionError> {
    word.letters()
        .iter()
        .map(RationalFunction::from_expr_algebraic)
        .collect()
}

fn prefixed_word(word: &HyperlogWord, root: &Expr) -> HyperlogWord {
    HyperlogWord::new(std::iter::once(root.clone()).chain(word.letters().iter().cloned()))
}

struct LetterGerm {
    start: Option<LeadingMonomial>,
    end: Option<LeadingMonomial>,
}

impl LetterGerm {
    fn new(letter: &RationalFunction, variable: &Symbol) -> Result<Self, FibrationError> {
        let start = leading_at_zero(letter, variable)?;
        let end = leading_at_zero(&RationalFunction::one().sub(letter)?, variable)?;
        let positive = |term: &LeadingMonomial| {
            term.coefficient
                .as_rational()
                .is_some_and(|coefficient| coefficient.is_positive())
        };
        if start.as_ref().is_some_and(positive) && end.as_ref().is_some_and(positive) {
            return Err(FibrationError::InteriorLetter(letter.to_expr()?));
        }
        Ok(Self { start, end })
    }
}

fn regularized_boundary(germs: &[&LetterGerm]) -> Result<Constants, FibrationError> {
    let one = Expr::integer(1);
    if germs
        .iter()
        .all(|germ| germ.end.as_ref().is_some_and(|term| term.order <= 0))
    {
        return from_zero(germs.iter().map(|germ| &germ.start).collect(), &one);
    }

    // Split at 1/2 before reflecting the endpoint cluster by u = 1 - t.
    // Path reversal reverses the word and contributes (-1)^weight.
    let midpoint =
        Expr::from_normalized_rational(num_rational::BigRational::new(1.into(), 2.into()));
    let mut result = Constants::new();
    for cut in 0..=germs.len() {
        symrs_core::check_cancelled()?;
        let (prefix, suffix) = germs.split_at(cut);
        let right = from_zero(
            prefix.iter().rev().map(|germ| &germ.end).collect(),
            &midpoint,
        )?;
        let left = from_zero(suffix.iter().map(|germ| &germ.start).collect(), &midpoint)?;
        let sign = integer(if cut % 2 == 0 { 1 } else { -1 });
        accumulate_product(&mut result, &right, &left, &sign)?;
    }
    Ok(result)
}

fn from_zero(
    letters: Vec<&Option<LeadingMonomial>>,
    endpoint: &Expr,
) -> Result<Constants, FibrationError> {
    let scales: BTreeSet<_> = std::iter::once(0)
        .chain(
            letters
                .iter()
                .filter_map(|letter| letter.as_ref().map(|a| a.order))
                .filter(|&v| v > 0),
        )
        .collect();

    // Chen composition, from the innermost scale to the outermost. Cut
    // between scales x^a and x^b at x^((a+b)/2). At scale x^a the normalized
    // endpoints are 0 and infinity (outermost upper endpoint stays finite).
    // Far letters integrate to O(x^delta log^k x); nearer letters become zero
    // with an error of the same form because the lower cut is above them.
    // Changes of tangent at the monomial cuts only add positive log powers;
    // the constant term is multiplicative on these power-log asymptotics.
    let mut suffixes = vec![Constants::new(); letters.len()];
    suffixes.push(BTreeMap::from([(Vec::new(), RationalFunction::one())]));
    for scale in scales.into_iter().rev() {
        let fixed = letters
            .iter()
            .map(|letter| match letter {
                Some(term) if term.order < scale => None,
                Some(term) if term.order == scale => Some(term.coefficient.clone()),
                _ => Some(RationalFunction::zero()),
            })
            .collect::<Vec<_>>();
        let mut next = Vec::with_capacity(suffixes.len());
        for start in 0..suffixes.len() {
            symrs_core::check_cancelled()?;
            let mut value = suffixes[start].clone();
            let mut word = Vec::new();
            for (letter, tail) in fixed[start..].iter().zip(&suffixes[start + 1..]) {
                let Some(letter) = letter else { break };
                word.push(letter.clone());
                if tail.is_empty() {
                    continue;
                }
                let local = if scale == 0 {
                    finite_value(&word_from_rationals(&word)?, endpoint)?
                } else {
                    iterated_constant_at_infinity(&word)?
                };
                accumulate_product(&mut value, &local, tail, &RationalFunction::one())?;
            }
            next.push(value);
        }
        suffixes = next;
    }
    Ok(suffixes.swap_remove(0))
}

fn iterated_constant_at_infinity(
    letters: &[RationalFunction],
) -> Result<Constants, FibrationError> {
    let mut result = Constants::new();
    for (word, scalar) in infinity_value(letters)? {
        for (constants, coefficient) in finite_value(&HyperlogWord::new(word), &Expr::integer(1))? {
            add(&mut result, constants, scalar.mul(&coefficient)?)?;
        }
    }
    Ok(result)
}

fn finite_value(word: &HyperlogWord, endpoint: &Expr) -> Result<Constants, FibrationError> {
    let log = Expr::apply("Log", [endpoint.clone()]);
    let mut result = Constants::new();
    for term in word.regularize() {
        symrs_core::check_cancelled()?;
        if term.log_power() > 0 && endpoint == &Expr::integer(1) {
            continue;
        }
        let word = term.word();
        let mut constants = vec![log.clone(); term.log_power()];
        match word.weight() {
            0 => (),
            1 => constants.push(word.to_expr(endpoint)),
            _ => constants.push(word.to_formal_expr(endpoint)),
        }
        constants.sort_unstable();
        let mut coefficient = RationalFunction::from_expr_algebraic(term.coefficient())?;
        for n in 2..=term.log_power() {
            coefficient = coefficient.div(&integer(n as i64))?;
        }
        add(&mut result, constants, coefficient)?;
    }
    Ok(result)
}

fn log_argument(
    endpoint: &RationalFunction,
    argument: &Expr,
    rebaser: &mut Rebaser<'_>,
) -> Result<Combination, FibrationError> {
    let leading = leading_at_zero(endpoint, rebaser.variable)?
        .expect("the zero endpoint was handled before normalization");
    if leading
        .coefficient
        .as_rational()
        .is_some_and(|coefficient| coefficient.is_negative())
    {
        return Err(FibrationError::NonpositiveArgument(argument.clone()));
    }
    let mut result = Combination::new();
    if !leading.coefficient.is_one() {
        let log = Expr::apply("Log", [leading.coefficient.to_expr()?]);
        result.insert((HyperlogWord::new([]), vec![log]), RationalFunction::one());
    }
    for (root, order) in rebaser.divisors(endpoint)? {
        result.insert(
            (HyperlogWord::new([root.clone()]), Vec::new()),
            integer(*order),
        );
    }
    Ok(result)
}

fn shuffle_product(
    left: &Combination,
    right: &Combination,
    scale: &RationalFunction,
) -> Result<Combination, FibrationError> {
    let mut result = Combination::new();
    for ((a_word, a_constants), a) in left {
        for ((b_word, b_constants), b) in right {
            let constants = joined(a_constants, b_constants);
            let coefficient = a.mul(b)?.mul(scale)?;
            for word in a_word.shuffle(b_word) {
                symrs_core::check_cancelled()?;
                add(&mut result, (word, constants.clone()), coefficient.clone())?;
            }
        }
    }
    Ok(result)
}

fn accumulate_product(
    output: &mut Constants,
    left: &Constants,
    right: &Constants,
    scale: &RationalFunction,
) -> Result<(), FibrationError> {
    for (a_factors, a) in left {
        for (b_factors, b) in right {
            symrs_core::check_cancelled()?;
            add(output, joined(a_factors, b_factors), a.mul(b)?.mul(scale)?)?;
        }
    }
    Ok(())
}

fn joined(a: &[Expr], b: &[Expr]) -> Vec<Expr> {
    let mut factors = a.to_vec();
    factors.extend_from_slice(b);
    factors.sort_unstable();
    factors
}

fn add<K: Ord>(
    output: &mut BTreeMap<K, RationalFunction>,
    key: K,
    value: RationalFunction,
) -> Result<(), RationalFunctionError> {
    if value.is_zero() {
        return Ok(());
    }
    match output.entry(key) {
        Entry::Vacant(entry) => {
            entry.insert(value);
        }
        Entry::Occupied(mut entry) => {
            let sum = entry.get().add(&value)?;
            if sum.is_zero() {
                entry.remove();
            } else {
                entry.insert(sum);
            }
        }
    }
    Ok(())
}

fn word_from_rationals(
    letters: &[RationalFunction],
) -> Result<HyperlogWord, RationalFunctionError> {
    Ok(HyperlogWord::new(
        letters
            .iter()
            .map(RationalFunction::to_expr)
            .collect::<Result<Vec<_>, _>>()?,
    ))
}

fn unit() -> Combination {
    BTreeMap::from([((HyperlogWord::new([]), Vec::new()), RationalFunction::one())])
}

fn into_terms(terms: Combination) -> Vec<FibrationTerm> {
    terms
        .into_iter()
        .map(|((word, constants), coefficient)| FibrationTerm {
            constants,
            word,
            coefficient,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use num_traits::ToPrimitive;
    use symrs_core::ExprView;

    use super::*;
    use crate::hyperlog::numeric::evaluate_real;

    #[test]
    fn collapsing_letters_on_both_ends_have_signed_dlogs() {
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let one = Expr::integer(1);
        let left = HyperlogWord::new([Expr::mul([Expr::integer(-2), x.clone()])]);
        let right = HyperlogWord::new([Expr::add([
            one.clone(),
            Expr::mul([Expr::integer(2), x.clone()]),
        ])]);
        let logarithm = Expr::apply("Log", [Expr::rational(1, 2).unwrap()]);
        let expected = vec![
            term([], vec![logarithm], 1),
            term([Expr::rational(-1, 2).unwrap()], vec![], 1),
            term([Expr::integer(0)], vec![], -1),
        ];
        assert_eq!(
            change_fibration_basis(&left, &one, variable).unwrap(),
            expected
        );
        let right = change_fibration_basis(&right, &one, variable).unwrap();
        for x in [0.125_f64, 0.4] {
            assert_near(evaluate_basis(&right, x), (2.0 * x / (1.0 + 2.0 * x)).ln());
        }
    }

    #[test]
    fn distinct_valuation_scales_give_a_nonzero_weight_two_boundary() {
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let one = Expr::integer(1);
        let word = HyperlogWord::new([
            Expr::mul([Expr::integer(-1), x.clone()]),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(x.clone(), 2).unwrap(),
                Expr::pow(
                    Expr::add([one.clone(), Expr::mul([Expr::integer(2), x.clone()])]),
                    -1,
                )
                .unwrap(),
            ]),
        ]);
        let terms = change_fibration_basis(&word, &one, variable).unwrap();
        let boundary = terms
            .iter()
            .filter(|term| term.word.is_empty())
            .collect::<Vec<_>>();
        let zeta = Expr::apply("G", [Expr::integer(0), one.clone(), one]);
        assert_eq!(boundary, [&term([], vec![zeta], 1)]);
        for x in [0.125_f64, 0.4] {
            assert_near(
                evaluate_basis(&terms, x),
                numeric_word(&[-x, -x * x / (1.0 + 2.0 * x)], 1.0),
            );
        }
    }

    #[test]
    fn moving_argument_with_clusters_on_both_ends() {
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let one = Expr::integer(1);
        let endpoint = Expr::pow(Expr::add([one.clone(), x.clone()]), -1).unwrap();
        let word = HyperlogWord::new([
            Expr::mul([
                Expr::add([one, Expr::mul([Expr::integer(2), x.clone()])]),
                endpoint.clone(),
            ]),
            Expr::mul([Expr::integer(-1), x.clone(), endpoint.clone()]),
        ]);
        let terms = change_fibration_basis(&word, &endpoint, variable).unwrap();
        for x in [0.125_f64, 0.4] {
            let z = (1.0 + x).recip();
            assert_near(
                evaluate_basis(&terms, x),
                numeric_word(&[(1.0 + 2.0 * x) * z, -x * z], z),
            );
        }
    }

    #[test]
    fn diverging_letters_repeated_letters_and_exact_endpoint_are_distinguished() {
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let one = Expr::integer(1);
        let negative = Expr::mul([Expr::integer(-1), x.clone()]);
        let diverging = Expr::mul([Expr::integer(-1), Expr::pow(x.clone(), -1).unwrap()]);
        let word = HyperlogWord::new([diverging, negative.clone()]);
        let terms = change_fibration_basis(&word, &one, variable).unwrap();
        assert!(terms.iter().all(|term| !term.word.is_empty()));
        for x in [0.125_f64, 0.4] {
            assert_near(
                evaluate_basis(&terms, x),
                numeric_word(&[-x.recip(), -x], 1.0),
            );
        }
        let word = HyperlogWord::new([negative.clone(), negative.clone()]);
        let terms = change_fibration_basis(&word, &one, variable).unwrap();
        assert_near(
            evaluate_basis(&terms, 0.4),
            numeric_word(&[-0.4, -0.4], 1.0),
        );
        let word = HyperlogWord::new([negative, one.clone()]);
        let terms = change_fibration_basis(&word, &one, variable).unwrap();
        assert_near(evaluate_basis(&terms, 0.4), numeric_word(&[-0.4, 1.0], 1.0));
    }

    #[test]
    fn argument_scaling_preserves_the_trailing_zero_tangent() {
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let zero = Expr::integer(0);
        let word = HyperlogWord::new([zero.clone(), zero.clone()]);
        let endpoint = Expr::mul([Expr::integer(2), x.clone()]);
        let terms = change_fibration_basis(&word, &endpoint, variable).unwrap();
        let log_two = Expr::apply("Log", [Expr::integer(2)]);
        assert_eq!(
            terms,
            [
                FibrationTerm {
                    constants: vec![log_two.clone(), log_two.clone()],
                    word: HyperlogWord::new([]),
                    coefficient: integer(2).reciprocal().unwrap()
                },
                term([zero.clone()], vec![log_two], 1),
                term([zero.clone(), zero], vec![], 1),
            ]
        );
        let word = HyperlogWord::new([x.clone()]);
        let endpoint = Expr::mul([Expr::integer(-1), x.clone()]);
        let terms = change_fibration_basis(&word, &endpoint, variable).unwrap();
        assert_near(evaluate_basis(&terms, 0.4), 2_f64.ln());
    }

    #[test]
    fn ambiguous_germs_are_explicit_errors() {
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let one = Expr::integer(1);
        let word = HyperlogWord::new([x.clone()]);
        assert!(matches!(
            change_fibration_basis(&word, &one, variable),
            Err(FibrationError::InteriorLetter(_))
        ));
        assert!(matches!(
            change_fibration_basis(&word, &x, variable),
            Err(FibrationError::LeadingEndpointLetter)
        ));
        let word = HyperlogWord::new([Expr::integer(0)]);
        assert!(matches!(
            change_fibration_basis(&word, &Expr::integer(-1), variable),
            Err(FibrationError::NonpositiveArgument(_))
        ));
    }

    #[test]
    fn summed_dlogs_cancel_before_quadratic_factorization() {
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let (a, b) = cancelling_letters(&x);
        let a = HyperlogWord::new([a]);
        let b = HyperlogWord::new([b]);
        assert!(matches!(
            change_fibration_basis(&a, &Expr::integer(1), variable),
            Err(FibrationError::Kernel(RationalKernelError::Nonlinear(_)))
        ));
        assert_eq!(
            change_unit_endpoint_sum_basis(&[(a, integer(1)), (b, integer(-1))], variable, &[])
                .unwrap(),
            [term([Expr::integer(-1)], vec![], 1)]
        );
    }

    #[test]
    fn summed_differential_drops_zero_multipliers_before_rebasing_short_words() {
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let (a, b) = cancelling_letters(&x);
        let c = Expr::integer(-2);
        // The shuffle of [a] with [c], minus the shuffle of [b] with [c].
        // Neither [a] nor [b] itself has a linear dlog alphabet.
        let source = [
            (HyperlogWord::new([a.clone(), c.clone()]), integer(1)),
            (HyperlogWord::new([c.clone(), a]), integer(1)),
            (HyperlogWord::new([b.clone(), c.clone()]), integer(-1)),
            (HyperlogWord::new([c, b]), integer(-1)),
        ];
        let logarithm = Expr::apply("Log", [Expr::rational(3, 2).unwrap()]);
        assert_eq!(
            change_unit_endpoint_sum_basis(&source, variable, &[]).unwrap(),
            [term([Expr::integer(-1)], vec![logarithm], 1)]
        );
    }

    #[test]
    fn summed_basis_rejects_variable_dependent_weights() {
        let x = Symbol::new("x");
        let source = [(HyperlogWord::new([]), RationalFunction::variable(x.clone()))];
        assert!(matches!(
            change_unit_endpoint_sum_basis(&source, &x, &[]),
            Err(FibrationError::DependentWeight(_))
        ));
    }

    fn cancelling_letters(x: &Expr) -> (Expr, Expr) {
        // Their logarithm arguments are q and q/(1+x), where q = 2+x^2.
        let x2 = Expr::pow(x.clone(), 2).unwrap();
        let a = Expr::mul([
            Expr::integer(-1),
            Expr::pow(Expr::add([Expr::integer(1), x2.clone()]), -1).unwrap(),
        ]);
        let b = Expr::mul([
            Expr::add([Expr::integer(-1), Expr::mul([Expr::integer(-1), x.clone()])]),
            Expr::pow(
                Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(-1), x.clone()]),
                    x2,
                ]),
                -1,
            )
            .unwrap(),
        ]);
        (a, b)
    }

    fn term<const N: usize>(
        letters: [Expr; N],
        constants: Vec<Expr>,
        coefficient: i64,
    ) -> FibrationTerm {
        FibrationTerm {
            constants,
            word: HyperlogWord::new(letters),
            coefficient: integer(coefficient),
        }
    }

    fn evaluate_basis(terms: &[FibrationTerm], x: f64) -> f64 {
        terms
            .iter()
            .map(|term| {
                let letters = term.word.letters().iter().map(real).collect::<Vec<_>>();
                let factors: f64 = term.constants.iter().map(real).product();
                term.coefficient.as_rational().unwrap().to_f64().unwrap()
                    * factors
                    * numeric_word(&letters, x)
            })
            .sum()
    }

    fn real(expression: &Expr) -> f64 {
        match expression.view() {
            ExprView::Rational(r) => r.to_f64().unwrap(),
            ExprView::Function { function, args } => match (function.name(), args) {
                ("Log", [argument]) => real(argument).ln(),
                ("G", [..]) => {
                    let (point, letters) = args.split_last().unwrap();
                    let letters = letters.iter().map(real).collect::<Vec<_>>();
                    numeric_word(&letters, real(point))
                }
                _ => panic!("cannot evaluate {expression}"),
            },
            _ => panic!("cannot evaluate {expression}"),
        }
    }

    fn numeric_word(letters: &[f64], x: f64) -> f64 {
        let value = evaluate_real(letters, x)
            .expect("real off-path hyperlogarithm")
            .value;
        assert!(value.im.abs() < 1e-12);
        value.re
    }

    fn assert_near(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }
}
