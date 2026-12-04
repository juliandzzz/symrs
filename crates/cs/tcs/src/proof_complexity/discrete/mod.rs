//! Exact refutation checking for Resolution and integer Cutting Planes.

use std::borrow::Cow;

use num_bigint::{BigInt, Sign};
use num_integer::Integer;
use num_traits::Zero;

use crate::{TcsError, TcsLimits};

/// One Resolution inference. Axiom and proof-line indices are zero-based.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolutionStep {
    /// Use the input clause at this index.
    Axiom(usize),
    /// Delete `pivot` from `left` and its negation from `right`, then take the
    /// union of the remainders. Both premises must precede this line.
    Resolve {
        /// Index of the premise containing `pivot`.
        left: usize,
        /// Index of the premise containing `-pivot`.
        right: usize,
        /// Signed DIMACS literal to remove from the left premise.
        pivot: isize,
    },
}

/// Measures of the supplied Resolution refutation, not minima over all proofs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolutionStats {
    /// Number of proof lines, including any axiom uses.
    pub size: usize,
    /// Maximum number of distinct literals on a proof line.
    pub width: usize,
}

/// An inequality `coefficients · x >= rhs` over integer variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CuttingPlanesInequality {
    /// Coefficients in the input variable order, including zeros.
    pub coefficients: Vec<BigInt>,
    /// Integer right-hand side.
    pub rhs: BigInt,
}

/// One Cutting Planes inference. Axiom and proof-line indices are zero-based.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CuttingPlanesStep {
    /// Use the input inequality at this index.
    Axiom(usize),
    /// Sum preceding lines with nonnegative integer multipliers.
    Combine {
        /// Pairs of preceding proof-line indices and integer multipliers.
        terms: Vec<(usize, BigInt)>,
    },
    /// Divide a preceding line by a positive integer that divides every
    /// coefficient on the left. Round the right-hand side toward `+∞`.
    Divide {
        /// Index of the premise.
        line: usize,
        /// Positive integer divisor.
        divisor: BigInt,
    },
}

/// Measures of the supplied Cutting Planes refutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CuttingPlanesStats {
    /// Number of proof lines, including any axiom uses.
    pub size: usize,
    /// Division depth of the final contradiction, not the minimum CG rank of
    /// the input. Axioms have rank zero, combinations take the maximum rank of
    /// the nonzero-weight premises (zero for empty support), and each division
    /// adds one even if the right-hand side is already divisible.
    pub rank: usize,
}

/// Replays Resolution and requires an empty clause on the final line.
///
/// Axioms use signed DIMACS literals with absolute IDs in `1..=variable_count`,
/// as in SymRS Tseitin CNF. Clauses are sets: order and repeated copies of a
/// literal do not affect inference or width. Tautologies are allowed. The
/// checker computes each conclusion itself and does not apply weakening.
///
/// # Errors
///
/// Returns [`TcsError::InvalidInput`] for malformed axioms, invalid premises
/// or pivots, or a missing final empty clause. Returns
/// [`TcsError::LimitExceeded`] when replay exceeds the resource budgets.
pub fn verify_resolution_refutation(
    variable_count: usize,
    axioms: &[Vec<isize>],
    proof: &[ResolutionStep],
    limits: &TcsLimits,
) -> Result<ResolutionStats, TcsError> {
    let mut budget = ProofWork::new(resource_sum(axioms.len(), proof.len())?, limits)?;
    let axioms = normalize_axioms(variable_count, axioms, &mut budget)?;
    let mut lines: Vec<Cow<'_, [isize]>> = Vec::with_capacity(proof.len());
    let mut width = 0;
    for &step in proof {
        let clause = match step {
            ResolutionStep::Axiom(index) => Cow::Borrowed(
                axioms
                    .get(index)
                    .ok_or(TcsError::InvalidInput("unknown Resolution axiom"))?
                    .as_slice(),
            ),
            ResolutionStep::Resolve { left, right, pivot } => Cow::Owned(resolvent(
                earlier_line(&lines, left)?,
                earlier_line(&lines, right)?,
                pivot,
                &mut budget,
            )?),
        };
        width = width.max(clause.len());
        lines.push(clause);
    }
    if !lines.last().is_some_and(|clause| clause.is_empty()) {
        return Err(TcsError::InvalidInput(
            "Resolution must end with the empty clause",
        ));
    }
    Ok(ResolutionStats {
        size: lines.len(),
        width,
    })
}

/// Replays Cutting Planes and requires `0 >= b` with `b > 0` on the final line.
///
/// Variables range over all integers; for a Boolean encoding, supply any
/// variable bounds explicitly as axioms. The checker uses arbitrary-precision
/// integer arithmetic and computes all conclusions from the supplied rules.
///
/// # Errors
///
/// Returns [`TcsError::InvalidInput`] for malformed axioms, invalid premises,
/// negative weights, invalid division, or a missing final contradiction.
/// Returns [`TcsError::LimitExceeded`] when replay exceeds the resource budgets.
pub fn verify_cutting_planes_refutation(
    variable_count: usize,
    axioms: &[CuttingPlanesInequality],
    proof: &[CuttingPlanesStep],
    limits: &TcsLimits,
) -> Result<CuttingPlanesStats, TcsError> {
    if axioms.is_empty() {
        return Err(TcsError::InvalidInput(
            "Cutting Planes requires input axioms",
        ));
    }
    let rows = resource_sum(axioms.len(), proof.len())?;
    let mut budget = ProofWork::new(rows, limits)?;
    budget.reserve_matrix(rows, resource_sum(variable_count, 1)?)?;
    if axioms
        .iter()
        .any(|axiom| axiom.coefficients.len() != variable_count)
    {
        return Err(TcsError::InvalidInput(
            "Cutting Planes axiom has the wrong number of coefficients",
        ));
    }

    let mut lines = Vec::with_capacity(proof.len());
    for step in proof {
        let line = match step {
            CuttingPlanesStep::Axiom(index) => (
                Cow::Borrowed(
                    axioms
                        .get(*index)
                        .ok_or(TcsError::InvalidInput("unknown Cutting Planes axiom"))?,
                ),
                0,
            ),
            CuttingPlanesStep::Combine { terms } => {
                let (inequality, rank) = combine(variable_count, &lines, terms, &mut budget)?;
                (Cow::Owned(inequality), rank)
            }
            CuttingPlanesStep::Divide { line, divisor } => {
                let (inequality, rank) = earlier_line(&lines, *line)?;
                (
                    Cow::Owned(divide(inequality, divisor, &mut budget)?),
                    resource_sum(*rank, 1)?,
                )
            }
        };
        lines.push(line);
    }
    if let Some((inequality, rank)) = lines.last()
        && inequality.rhs.sign() == Sign::Plus
    {
        budget.charge(inequality.coefficients.len())?;
        if inequality.coefficients.iter().all(Zero::is_zero) {
            return Ok(CuttingPlanesStats {
                size: lines.len(),
                rank: *rank,
            });
        }
    }
    Err(TcsError::InvalidInput(
        "Cutting Planes must end with a positive constant bound on zero",
    ))
}

fn normalize_axioms(
    variable_count: usize,
    axioms: &[Vec<isize>],
    budget: &mut ProofWork<'_>,
) -> Result<Vec<Vec<isize>>, TcsError> {
    axioms
        .iter()
        .map(|axiom| {
            budget.reserve_clause(axiom.len())?;
            for &literal in axiom {
                if literal == 0 || literal == isize::MIN || literal.unsigned_abs() > variable_count
                {
                    return Err(TcsError::InvalidInput("invalid Resolution literal"));
                }
            }
            let mut clause = axiom.clone();
            clause.sort_unstable();
            clause.dedup();
            Ok(clause)
        })
        .collect()
}

fn resolvent(
    left: &[isize],
    right: &[isize],
    pivot: isize,
    budget: &mut ProofWork<'_>,
) -> Result<Vec<isize>, TcsError> {
    let opposite = pivot
        .checked_neg()
        .filter(|&literal| literal != 0)
        .ok_or(TcsError::InvalidInput("invalid Resolution pivot"))?;
    budget.charge(bit_width(left.len()) + bit_width(right.len()) + 2)?;
    let left_pos = left
        .binary_search(&pivot)
        .map_err(|_| TcsError::InvalidInput("Resolution left premise is missing its pivot"))?;
    let right_pos = right
        .binary_search(&opposite)
        .map_err(|_| TcsError::InvalidInput("Resolution right premise is missing its pivot"))?;
    let width = resource_sum(left.len() - 1, right.len() - 1)?;
    budget.reserve_clause(width)?;
    let mut clause = Vec::new();
    clause
        .try_reserve_exact(width)
        .map_err(|_| TcsError::LimitExceeded("Resolution clause capacity"))?;
    clause.extend_from_slice(&left[..left_pos]);
    clause.extend_from_slice(&left[left_pos + 1..]);
    clause.extend_from_slice(&right[..right_pos]);
    clause.extend_from_slice(&right[right_pos + 1..]);
    clause.sort_unstable();
    clause.dedup();
    Ok(clause)
}

fn bit_width(value: usize) -> usize {
    (usize::BITS - value.leading_zeros()) as usize
}

fn combine(
    variable_count: usize,
    lines: &[(Cow<'_, CuttingPlanesInequality>, usize)],
    terms: &[(usize, BigInt)],
    budget: &mut ProofWork<'_>,
) -> Result<(CuttingPlanesInequality, usize), TcsError> {
    budget.charge(resource_sum(variable_count, terms.len())?)?;
    let mut coefficients = vec![BigInt::ZERO; variable_count];
    let mut rhs = BigInt::ZERO;
    let mut rank = 0;
    for (index, weight) in terms {
        let (premise, premise_rank) = earlier_line(lines, *index)?;
        match weight.sign() {
            Sign::Minus => {
                return Err(TcsError::InvalidInput("negative Cutting Planes multiplier"));
            }
            Sign::NoSign => continue,
            Sign::Plus => rank = rank.max(*premise_rank),
        }
        let weight_words = integer_words(weight)?;
        for (sum, coefficient) in coefficients.iter_mut().zip(&premise.coefficients) {
            add_weighted(sum, coefficient, weight, weight_words, budget)?;
        }
        add_weighted(&mut rhs, &premise.rhs, weight, weight_words, budget)?;
    }
    Ok((CuttingPlanesInequality { coefficients, rhs }, rank))
}

fn add_weighted(
    sum: &mut BigInt,
    value: &BigInt,
    weight: &BigInt,
    weight_words: usize,
    budget: &mut ProofWork<'_>,
) -> Result<(), TcsError> {
    let value_words = integer_words(value)?;
    let product_words = resource_sum(value_words, weight_words)?;
    let multiplication = resource_product(value_words, weight_words)?;
    let addition = integer_words(sum)?.max(product_words);
    budget.charge(resource_sum(multiplication, addition)?)?;
    *sum += value * weight;
    Ok(())
}

fn divide(
    premise: &CuttingPlanesInequality,
    divisor: &BigInt,
    budget: &mut ProofWork<'_>,
) -> Result<CuttingPlanesInequality, TcsError> {
    if divisor.sign() != Sign::Plus {
        return Err(TcsError::InvalidInput(
            "Cutting Planes divisor must be positive",
        ));
    }
    budget.charge(premise.coefficients.len())?;
    let divisor_words = integer_words(divisor)?;
    let mut coefficients = Vec::with_capacity(premise.coefficients.len());
    for coefficient in &premise.coefficients {
        budget.charge(resource_product(
            integer_words(coefficient)?,
            divisor_words,
        )?)?;
        let (quotient, remainder) = coefficient.div_rem(divisor);
        if !remainder.is_zero() {
            return Err(TcsError::InvalidInput(
                "Cutting Planes divisor must divide every left coefficient",
            ));
        }
        coefficients.push(quotient);
    }
    budget.charge(resource_product(
        integer_words(&premise.rhs)?,
        divisor_words,
    )?)?;
    Ok(CuttingPlanesInequality {
        coefficients,
        rhs: premise.rhs.div_ceil(divisor),
    })
}

fn integer_words(value: &BigInt) -> Result<usize, TcsError> {
    // Use fixed 32-bit words so resource decisions do not depend on limb layout.
    usize::try_from(value.bits().div_ceil(32).max(1))
        .map_err(|_| TcsError::LimitExceeded("proof integer size"))
}

fn earlier_line<T>(lines: &[T], index: usize) -> Result<&T, TcsError> {
    lines.get(index).ok_or(TcsError::InvalidInput(
        "proof premise must be an earlier line",
    ))
}

struct ProofWork<'a> {
    limits: &'a TcsLimits,
    operations: usize,
    matrix_entries: usize,
}

impl<'a> ProofWork<'a> {
    fn new(states: usize, limits: &'a TcsLimits) -> Result<Self, TcsError> {
        limits.require_states(states)?;
        limits.require_work(states)?;
        Ok(Self {
            limits,
            operations: states,
            matrix_entries: 0,
        })
    }

    fn reserve_clause(&mut self, width: usize) -> Result<(), TcsError> {
        self.reserve_matrix(width, 1)?;
        self.charge(resource_product(width, bit_width(width) + 2)?)
    }

    fn reserve_matrix(&mut self, rows: usize, columns: usize) -> Result<(), TcsError> {
        self.matrix_entries = resource_sum(self.matrix_entries, resource_product(rows, columns)?)?;
        self.limits.require_matrix(self.matrix_entries, 1)
    }

    fn charge(&mut self, amount: usize) -> Result<(), TcsError> {
        self.operations = resource_sum(self.operations, amount)?;
        self.limits.require_work(self.operations)
    }
}

fn resource_sum(left: usize, right: usize) -> Result<usize, TcsError> {
    left.checked_add(right).ok_or(TcsError::LimitExceeded(
        "proof resource accounting overflow",
    ))
}

fn resource_product(left: usize, right: usize) -> Result<usize, TcsError> {
    left.checked_mul(right).ok_or(TcsError::LimitExceeded(
        "proof resource accounting overflow",
    ))
}

#[cfg(test)]
mod tests;
