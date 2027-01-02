//! Exact homogeneous BCH, ordered-simplex Magnus, and second-quantized similarity series.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::noncommutative::{NcPolynomial, NcWord};
use symrs_core::{BudgetExceeded, Symbol, WorkGuard};
use thiserror::Error;

use super::second_quant::{SqError, SqExpr, SqLimits, Vacuum};
use super::wick::{Projection, expand};

/// The exact free associative image of log(exp(A) exp(B)), truncated by word degree.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BchExpansion(NcPolynomial);

/// A rational multiple of [x₁, [x₂, …, [xₙ₋₁, xₙ] …]].
/// One argument denotes a single generator, not a bracket.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NestedCommutator<T> {
    arguments: Vec<T>,
    coefficient: BigRational,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ExpansionError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("expansion order {requested} exceeds the supported maximum {maximum}")]
    OrderLimit { requested: usize, maximum: usize },
    #[error("BCH expansion exhausted its step budget")]
    StepLimit,
}

impl From<BudgetExceeded> for ExpansionError {
    fn from(error: BudgetExceeded) -> Self {
        match error {
            BudgetExceeded::Cancelled(reason) => Self::Cancelled(reason),
            BudgetExceeded::Exhausted { .. } | BudgetExceeded::Overflow => Self::StepLimit,
        }
    }
}

/// Computes BCH by taking the homogeneous logarithm of the product of exponentials.
/// The budget counts updates of the word coefficient recurrence.
pub fn bch(
    a: &Symbol,
    b: &Symbol,
    order: usize,
    steps: usize,
) -> Result<BchExpansion, ExpansionError> {
    check_order(order, 16)?;
    let mut steps = WorkGuard::with_limit(Some(steps));
    let factorials = inverse_factorials(order);
    let mut terms = Vec::new();
    for degree in 1..=order {
        for bits in 0..(1usize << degree) {
            let word: Vec<_> = (0..degree)
                .rev()
                .map(|pos| bits & (1usize << pos) != 0)
                .collect();
            let coefficient = goldberg_coefficient(&word, &factorials, &mut steps)?;
            if !coefficient.is_zero() {
                terms.push((
                    NcWord::new(
                        word.iter()
                            .map(|&is_b| if is_b { b.clone() } else { a.clone() }),
                    ),
                    coefficient,
                ));
            }
        }
    }
    Ok(BchExpansion(NcPolynomial::from_terms(terms)))
}

/// The Magnus integrands on t₁ > t₂ > … > tₙ, through the requested order (0–4).
/// Argument `i` denotes the generator evaluated at tᵢ₊₁, never a fixed operator.
/// Terms of arity n are integrated over the n-dimensional simplex independently.
pub fn magnus(order: usize) -> Result<Vec<NestedCommutator<usize>>, ExpansionError> {
    check_order(order, 4)?;
    let mut terms = BTreeMap::new();
    for degree in 1..=order {
        let mut permutation: Vec<_> = (0..degree).collect();
        for_each_permutation(&mut permutation, 0, &mut |word| {
            let descents = word.windows(2).filter(|pair| pair[0] > pair[1]).count();
            let denominator = degree * degree * binomial(degree - 1, descents);
            let numerator = if descents % 2 == 0 { 1 } else { -1 };
            collect_bracket(
                &mut terms,
                word.to_vec(),
                BigRational::new(numerator.into(), denominator.into()),
            );
        });
    }
    Ok(bracket_terms(terms))
}

/// Computes the reference-normal-ordered coefficients of e⁻ᵀ H eᵀ through
/// adⁿ(H)/n!, inclusive. Stops early only when a commutator is exactly zero.
pub fn hausdorff(
    h: &SqExpr,
    t: &SqExpr,
    order: usize,
    vacuum: Vacuum,
    limits: SqLimits,
) -> Result<SqExpr, SqError> {
    similarity(h, t, order, vacuum, limits, Projection::Full)
}

/// Computes the vacuum expectation of the same truncated similarity series.
pub fn hausdorff_vev(
    h: &SqExpr,
    t: &SqExpr,
    order: usize,
    vacuum: Vacuum,
    limits: SqLimits,
) -> Result<SqExpr, SqError> {
    similarity(h, t, order, vacuum, limits, Projection::Vacuum)
}

impl BchExpansion {
    pub fn associative(&self) -> &NcPolynomial {
        &self.0
    }

    /// Dynkin–Specht–Wever projection of each homogeneous component.
    /// This is a right-nested expansion, not a choice of an independent Lie basis.
    pub fn commutators(&self) -> Vec<NestedCommutator<Symbol>> {
        let mut terms = BTreeMap::new();
        for (word, coeff) in self.0.terms() {
            collect_bracket(
                &mut terms,
                word.letters().to_vec(),
                coeff / BigInt::from(word.degree()),
            );
        }
        bracket_terms(terms)
    }
}

impl<T> NestedCommutator<T> {
    pub fn arguments(&self) -> &[T] {
        &self.arguments
    }

    pub fn coefficient(&self) -> &BigRational {
        &self.coefficient
    }
}

fn check_order(requested: usize, maximum: usize) -> Result<(), ExpansionError> {
    if requested <= maximum {
        Ok(())
    } else {
        Err(ExpansionError::OrderLimit { requested, maximum })
    }
}

fn inverse_factorials(order: usize) -> Vec<BigRational> {
    let mut factorial = BigInt::one();
    (0..=order)
        .map(|degree| {
            if degree > 0 {
                factorial *= degree;
            }
            BigRational::new(BigInt::one(), factorial.clone())
        })
        .collect()
}

fn goldberg_coefficient(
    word: &[bool],
    inverse_factorials: &[BigRational],
    steps: &mut WorkGuard,
) -> Result<BigRational, ExpansionError> {
    // table[k][i] is the coefficient of the length-i prefix in (exp(A)exp(B)-1)^k.
    let n = word.len();
    let mut table = vec![vec![BigRational::zero(); n + 1]; n + 1];
    table[0][0] = BigRational::one();
    for end in 1..=n {
        let (mut alphas, mut betas) = (0, 0);
        for start in (0..end).rev() {
            if word[start] {
                if alphas > 0 {
                    break;
                }
                betas += 1;
            } else {
                alphas += 1;
            }
            let coefficient = &inverse_factorials[alphas] * &inverse_factorials[betas];
            for k in 1..=start + 1 {
                steps.tick()?;
                let addend = &coefficient * &table[k - 1][start];
                table[k][end] += addend;
            }
        }
    }
    Ok(table
        .iter()
        .enumerate()
        .skip(1)
        .map(|(k, row)| {
            let divisor = BigInt::from(k);
            if k % 2 == 0 {
                &row[n] / -divisor
            } else {
                &row[n] / divisor
            }
        })
        .sum())
}

fn collect_bracket<T: Ord>(
    terms: &mut BTreeMap<Vec<T>, BigRational>,
    mut word: Vec<T>,
    mut coefficient: BigRational,
) {
    if let Some(last) = word.len().checked_sub(2) {
        match word[last].cmp(&word[last + 1]) {
            std::cmp::Ordering::Equal => return,
            std::cmp::Ordering::Greater => {
                word.swap(last, last + 1);
                coefficient = -coefficient;
            }
            std::cmp::Ordering::Less => {}
        }
    }
    *terms.entry(word).or_default() += coefficient;
}

fn bracket_terms<T>(terms: BTreeMap<Vec<T>, BigRational>) -> Vec<NestedCommutator<T>> {
    terms
        .into_iter()
        .filter(|(_, c)| !c.is_zero())
        .map(|(arguments, coefficient)| NestedCommutator {
            arguments,
            coefficient,
        })
        .collect()
}

fn for_each_permutation<T>(items: &mut [T], start: usize, visit: &mut impl FnMut(&[T])) {
    if start == items.len() {
        visit(items);
    } else {
        for next in start..items.len() {
            items.swap(start, next);
            for_each_permutation(items, start + 1, visit);
            items.swap(start, next);
        }
    }
}

fn binomial(n: usize, k: usize) -> usize {
    (1..=k).fold(1, |value, i| value * (n + 1 - i) / i)
}

fn similarity(
    h: &SqExpr,
    t: &SqExpr,
    order: usize,
    vacuum: Vacuum,
    limits: SqLimits,
    projection: Projection,
) -> Result<SqExpr, SqError> {
    if h.statistics() != t.statistics() {
        return Err(SqError::StatisticsMismatch);
    }
    let budget = &mut limits.budget();
    if order == 0 {
        return expand(h, vacuum, projection, budget);
    }
    let mut commutator = expand(h, vacuum, Projection::Full, budget)?;
    let excitation = expand(t, vacuum, Projection::Full, budget)?;
    let project = |expr: &SqExpr| match projection {
        Projection::Full => expr.clone(),
        Projection::Vacuum => SqExpr::from_terms(
            expr.statistics(),
            expr.terms()
                .filter(|(key, _)| key.operator_degree() == 0)
                .map(|(key, c)| (key.clone(), c.clone())),
        ),
    };
    let mut result = project(&commutator);
    let mut factorial = BigInt::one();
    for k in 1..=order {
        if commutator.is_zero() || excitation.is_zero() {
            break;
        }
        let next_projection = if k == order {
            projection
        } else {
            Projection::Full
        };
        let ht = expand(
            &commutator.multiply_bounded(&excitation, budget)?,
            vacuum,
            next_projection,
            budget,
        )?;
        let th = expand(
            &excitation.multiply_bounded(&commutator, budget)?,
            vacuum,
            next_projection,
            budget,
        )?;
        commutator = ht.sub(&th)?;
        factorial *= k;
        result = result.add(
            &project(&commutator).scale(&BigRational::new(BigInt::one(), factorial.clone())),
        )?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::SymbolicExprMatrix;
    use symrs_core::Expr;

    fn ratio(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    #[test]
    fn bch_matches_coefficients_and_dynkin_projection_through_degree_six() {
        let a = Symbol::new("A");
        let b = Symbol::new("B");
        let expansion = bch(&a, &b, 6, 100_000).unwrap();
        let coefficient = |word: &str| {
            let letters = NcWord::new(
                word.chars()
                    .map(|name| if name == 'A' { a.clone() } else { b.clone() }),
            );
            expansion
                .associative()
                .terms()
                .find(|&(key, _)| key == &letters)
                .map(|(_, c)| c.clone())
                .unwrap_or_default()
        };
        for (word, n, d) in [
            ("A", 1, 1),
            ("B", 1, 1),
            ("AB", 1, 2),
            ("BA", -1, 2),
            ("AAB", 1, 12),
            ("ABA", -1, 6),
            ("ABB", 1, 12),
            ("AABB", 1, 24),
            ("ABAB", -1, 12),
            ("AAAAB", -1, 720),
            ("BBBBA", -1, 720),
            ("AAAAA", 0, 1),
        ] {
            assert_eq!(coefficient(word), ratio(n, d), "coefficient of {word}");
        }
        assert!(
            expansion
                .associative()
                .terms()
                .any(|(word, _)| word.degree() == 6)
        );
        assert_eq!(
            expand_nested(&expansion.commutators(), Clone::clone),
            *expansion.associative()
        );
        let same = bch(&a, &a, 6, 100_000).unwrap();
        assert_eq!(
            same.associative(),
            &NcPolynomial::monomial(NcWord::new([a.clone()]), ratio(2, 1))
        );
        assert!(bch(&a, &b, 0, 0).unwrap().associative().is_zero());
        assert_eq!(bch(&a, &b, 1, 0), Err(ExpansionError::StepLimit));
        assert!(matches!(
            bch(&a, &b, 17, 100),
            Err(ExpansionError::OrderLimit { .. })
        ));
    }

    #[test]
    fn bch_matrix_image_matches_independent_matrix_logarithm() {
        const ORDER: usize = 5;
        let [a, b] = ["A", "B"].map(Symbol::new);
        let matrix_a = matrix([[0, 1], [0, 0]]);
        let matrix_b = matrix([[0, 0], [1, 0]]);
        let zero = matrix([[0, 0], [0, 0]]);
        let identity = matrix([[1, 0], [0, 1]]);
        let a_plus_b = matrix_a.add(&matrix_b).unwrap();
        let ab = matrix_a.mul(&matrix_b).unwrap();
        let mut expected = vec![zero.clone(); ORDER + 1];
        let mut power = vec![zero.clone(); ORDER + 1];
        power[0] = identity.clone();
        for k in 1..=ORDER {
            // exp(tA)exp(tB) - I = t(A+B) + t²AB since A² = B² = 0.
            let mut next = vec![zero.clone(); ORDER + 1];
            for degree in k..=ORDER {
                next[degree] = power[degree - 1].mul(&a_plus_b).unwrap();
                if degree >= 2 {
                    next[degree] = next[degree]
                        .add(&power[degree - 2].mul(&ab).unwrap())
                        .unwrap();
                }
                expected[degree] = expected[degree]
                    .add(&scale(
                        &next[degree],
                        ratio(if k % 2 == 0 { -1 } else { 1 }, k as i64),
                    ))
                    .unwrap();
            }
            power = next;
        }
        let mut actual = vec![zero; ORDER + 1];
        for (word, c) in bch(&a, &b, ORDER, 100_000).unwrap().associative().terms() {
            let evaluation = word.letters().iter().fold(identity.clone(), |acc, s| {
                acc.mul(if s == &a { &matrix_a } else { &matrix_b })
                    .unwrap()
            });
            actual[word.degree()] = actual[word.degree()]
                .add(&scale(&evaluation, c.clone()))
                .unwrap();
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn magnus_integrands_match_ordered_dyson_logarithm() {
        let expansion = magnus(4).unwrap();
        let symbols = ["t1", "t2", "t3", "t4"].map(Symbol::new);
        let associative = expand_nested(&expansion, |&i| symbols[i].clone());
        let mut dyson_log = Vec::new();
        for n in 1..=4usize {
            for_each_permutation(&mut (0..n).collect::<Vec<_>>(), 0, &mut |word| {
                let mut coefficient = BigRational::zero();
                for cuts in 0..(1usize << (n - 1)) {
                    if word
                        .windows(2)
                        .enumerate()
                        .any(|(i, pair)| pair[0] > pair[1] && cuts & (1 << i) == 0)
                    {
                        continue;
                    }
                    let k = i64::from(cuts.count_ones() + 1);
                    coefficient += ratio(if k % 2 == 0 { -1 } else { 1 }, k);
                }
                dyson_log.push((
                    NcWord::new(word.iter().map(|&i| symbols[i].clone())),
                    coefficient,
                ));
            });
        }
        assert_eq!(associative, NcPolynomial::from_terms(dyson_log));
        assert!(
            expansion
                .iter()
                .any(|t| t.arguments() == [0, 1] && *t.coefficient() == ratio(1, 2))
        );
        assert!(matches!(magnus(5), Err(ExpansionError::OrderLimit { .. })));
    }

    fn expand_nested<T>(
        terms: &[NestedCommutator<T>],
        generator: impl Fn(&T) -> Symbol,
    ) -> NcPolynomial {
        terms
            .iter()
            .map(|term| {
                let mut word = term
                    .arguments()
                    .iter()
                    .rev()
                    .map(&generator)
                    .map(|s| NcPolynomial::monomial(NcWord::new([s]), BigRational::one()));
                let result = word.next().unwrap();
                let bracket = word.fold(result, |right, left| &left * &right - &right * &left);
                bracket.scale(term.coefficient())
            })
            .sum()
    }

    fn matrix(a: [[i32; 2]; 2]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(
            a.into_iter()
                .map(|row| row.map(Expr::integer).into())
                .collect(),
        )
        .unwrap()
    }

    fn scale(matrix: &SymbolicExprMatrix, q: BigRational) -> SymbolicExprMatrix {
        let q = Expr::from_normalized_rational(q);
        SymbolicExprMatrix::from_triplets(
            matrix.rows(),
            matrix.columns(),
            matrix
                .iter_stored()
                .map(|(r, c, e)| (r, c, Expr::mul([q.clone(), e.clone()]))),
        )
        .unwrap()
    }
}
