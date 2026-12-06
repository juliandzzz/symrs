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
mod tests {
    use symrs::math::logic::BoolExpr;

    use super::*;
    use CuttingPlanesStep::{Axiom as LinearAxiom, Combine};
    use ResolutionStep::{Axiom as ClauseAxiom, Resolve};

    #[test]
    fn resolution_refutes_the_four_sign_patterns() {
        let axioms = [
            vec![2, 1, 1],
            vec![1, -2],
            vec![-1, 2],
            vec![-1, -2],
            vec![1, 2, 3],
        ];
        let proof = [
            ClauseAxiom(0),
            ClauseAxiom(1),
            Resolve {
                left: 0,
                right: 1,
                pivot: 2,
            }, // x
            ClauseAxiom(2),
            ClauseAxiom(3),
            Resolve {
                left: 3,
                right: 4,
                pivot: 2,
            }, // ¬x
            Resolve {
                left: 5,
                right: 2,
                pivot: -1,
            },
        ];
        assert_eq!(
            verify_resolution_refutation(3, &axioms, &proof, &TcsLimits::default()),
            Ok(ResolutionStats { size: 7, width: 2 }),
        );
    }

    #[test]
    fn resolution_accepts_symrs_tseitin_axioms_without_translation() {
        let cnf = BoolExpr::False.to_tseitin_cnf();
        assert_eq!(cnf.clauses(), &[vec![1], vec![-1]]);
        let proof = [
            ClauseAxiom(0),
            ClauseAxiom(1),
            Resolve {
                left: 0,
                right: 1,
                pivot: 1,
            },
        ];
        assert_eq!(
            verify_resolution_refutation(
                cnf.variable_count(),
                cnf.clauses(),
                &proof,
                &TcsLimits::default()
            ),
            Ok(ResolutionStats { size: 3, width: 1 }),
        );
    }

    #[test]
    fn resolution_width_includes_derived_lines_and_preserves_unselected_literals() {
        let axioms = [
            vec![-1, 1, 2],
            vec![-1, 4, 5],
            vec![1],
            vec![-2],
            vec![-4],
            vec![-5],
        ];
        let proof = [
            ClauseAxiom(0),
            ClauseAxiom(1),
            Resolve {
                left: 0,
                right: 1,
                pivot: 1,
            }, // ¬x₁ ∨ x₂ ∨ x₄ ∨ x₅
            ClauseAxiom(2),
            Resolve {
                left: 2,
                right: 3,
                pivot: -1,
            },
            ClauseAxiom(3),
            Resolve {
                left: 4,
                right: 5,
                pivot: 2,
            },
            ClauseAxiom(4),
            Resolve {
                left: 6,
                right: 7,
                pivot: 4,
            },
            ClauseAxiom(5),
            Resolve {
                left: 8,
                right: 9,
                pivot: 5,
            },
        ];
        assert_eq!(
            verify_resolution_refutation(5, &axioms, &proof, &TcsLimits::default()),
            Ok(ResolutionStats { size: 11, width: 4 }),
        );
    }

    #[test]
    fn resolution_rejects_invalid_axioms_pivots_and_references() {
        let limits = TcsLimits::default();
        for literal in [0, 3, -3, isize::MIN] {
            assert!(matches!(
                verify_resolution_refutation(
                    2,
                    &[vec![], vec![literal]],
                    &[ClauseAxiom(0)],
                    &limits
                ),
                Err(TcsError::InvalidInput(_)),
            ));
        }
        let axioms = [vec![1], vec![-1]];
        for invalid in [
            ClauseAxiom(2),
            Resolve {
                left: 0,
                right: 2,
                pivot: 1,
            },
            Resolve {
                left: 2,
                right: 1,
                pivot: 1,
            },
            Resolve {
                left: 0,
                right: 0,
                pivot: 1,
            },
            Resolve {
                left: 0,
                right: 1,
                pivot: -1,
            },
            Resolve {
                left: 0,
                right: 1,
                pivot: 2,
            },
            Resolve {
                left: 0,
                right: 1,
                pivot: 0,
            },
            Resolve {
                left: 0,
                right: 1,
                pivot: isize::MIN,
            },
        ] {
            let proof = [ClauseAxiom(0), ClauseAxiom(1), invalid];
            assert!(
                matches!(
                    verify_resolution_refutation(2, &axioms, &proof, &limits),
                    Err(TcsError::InvalidInput(_))
                ),
                "{invalid:?}"
            );
        }
    }

    #[test]
    fn resolution_rejects_removing_another_complementary_pair() {
        // x=true and y=false satisfy both axioms. The resolvent on x is y ∨ ¬y,
        // not the empty clause, even though the parents have two opposite pairs.
        let axioms = [vec![1, 2], vec![-1, -2]];
        let proof = [
            ClauseAxiom(0),
            ClauseAxiom(1),
            Resolve {
                left: 0,
                right: 1,
                pivot: 1,
            },
        ];
        assert!(matches!(
            verify_resolution_refutation(2, &axioms, &proof, &TcsLimits::default()),
            Err(TcsError::InvalidInput(_)),
        ));
    }

    #[test]
    fn resolution_requires_the_empty_clause_at_the_end() {
        let limits = TcsLimits::default();
        let axioms = [vec![], vec![1]];
        assert_eq!(
            verify_resolution_refutation(1, &axioms, &[ClauseAxiom(0)], &limits),
            Ok(ResolutionStats { size: 1, width: 0 }),
        );
        for proof in [&[][..], &[ClauseAxiom(0), ClauseAxiom(1)][..]] {
            assert!(matches!(
                verify_resolution_refutation(1, &axioms, proof, &limits),
                Err(TcsError::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn resolution_budgets_include_derived_clauses() {
        let axioms = [vec![1, 2], vec![-1], vec![-2]];
        let proof = [
            ClauseAxiom(0),
            ClauseAxiom(1),
            Resolve {
                left: 0,
                right: 1,
                pivot: 1,
            },
            ClauseAxiom(2),
            Resolve {
                left: 2,
                right: 3,
                pivot: 2,
            },
        ];
        for (limits, resource) in [
            (
                TcsLimits {
                    max_states: 7,
                    ..TcsLimits::default()
                },
                "states",
            ),
            (
                TcsLimits {
                    max_matrix_entries: 4,
                    ..TcsLimits::default()
                },
                "matrix entries",
            ),
            (
                TcsLimits {
                    max_work: 26,
                    ..TcsLimits::default()
                },
                "operations",
            ),
        ] {
            assert_eq!(
                verify_resolution_refutation(2, &axioms, &proof, &limits),
                Err(TcsError::LimitExceeded(resource))
            );
        }
    }

    #[test]
    fn cutting_planes_rounds_signed_bounds_and_counts_division_depth() {
        // The real solution x=1/4 is excluded by two cuts giving x >= 1 and
        // one giving -x >= 0. The final combination is 0 >= 3, of rank 2.
        let axioms = [inequality(&[4], 1), inequality(&[-4], -1)];
        let proof = [
            LinearAxiom(0),
            division(0, 2),
            division(1, 2),
            LinearAxiom(1),
            division(3, 4),
            combination(&[(2, 2), (4, 3), (2, 1)]),
        ];
        assert_eq!(
            verify_cutting_planes_refutation(1, &axioms, &proof, &TcsLimits::default()),
            Ok(CuttingPlanesStats { size: 6, rank: 2 }),
        );
    }

    #[test]
    fn cutting_planes_accepts_large_integers_and_bounds_their_work() {
        let large = BigInt::from(1) << 256usize;
        let axioms = [
            CuttingPlanesInequality {
                coefficients: vec![large.clone()],
                rhs: 1.into(),
            },
            CuttingPlanesInequality {
                coefficients: vec![-&large],
                rhs: (-1).into(),
            },
        ];
        let proof = [
            LinearAxiom(0),
            CuttingPlanesStep::Divide {
                line: 0,
                divisor: large.clone(),
            },
            LinearAxiom(1),
            CuttingPlanesStep::Divide {
                line: 2,
                divisor: large.clone(),
            },
            Combine {
                terms: vec![(1, large.clone()), (3, large)],
            },
        ];
        assert_eq!(
            verify_cutting_planes_refutation(1, &axioms, &proof, &TcsLimits::default()),
            Ok(CuttingPlanesStats { size: 5, rank: 1 }),
        );
        let limits = TcsLimits {
            max_work: 50,
            ..TcsLimits::default()
        };
        assert_eq!(
            verify_cutting_planes_refutation(1, &axioms, &proof, &limits),
            Err(TcsError::LimitExceeded("operations"))
        );
    }

    #[test]
    fn cutting_planes_rejects_steps_that_could_refute_satisfiable_inputs() {
        let limits = TcsLimits::default();
        // 0 >= -1 is always true, but multiplying by -1 without reversing >=
        // would produce the counterfeit contradiction 0 >= 1.
        assert!(matches!(
            verify_cutting_planes_refutation(
                0,
                &[inequality(&[], -1)],
                &[LinearAxiom(0), combination(&[(0, -1)])],
                &limits
            ),
            Err(TcsError::InvalidInput(_)),
        ));
        // x=1 satisfies x >= 1. Truncating the coefficient after dividing by 2
        // would turn this axiom into the same counterfeit contradiction.
        assert!(matches!(
            verify_cutting_planes_refutation(
                1,
                &[inequality(&[1], 1)],
                &[LinearAxiom(0), division(0, 2)],
                &limits
            ),
            Err(TcsError::InvalidInput(_)),
        ));
        // x=1 satisfies both; ceiling must not increment the exact quotient.
        let axioms = [inequality(&[2], 2), inequality(&[-1], -1)];
        let proof = [
            LinearAxiom(0),
            division(0, 2),
            LinearAxiom(1),
            combination(&[(1, 1), (2, 1)]),
        ];
        assert!(matches!(
            verify_cutting_planes_refutation(1, &axioms, &proof, &limits),
            Err(TcsError::InvalidInput(_))
        ));
    }

    #[test]
    fn cutting_planes_requires_cancellation_in_every_coordinate() {
        // The first two inequalities allow (x, y) = (-2, 1) and sum to y >= 1.
        // Only the third axiom (-y >= 0) lets the proof finish as 0 >= 1.
        let axioms = [
            inequality(&[1, 2], 0),
            inequality(&[-1, -1], 1),
            inequality(&[0, -1], 0),
        ];
        let proof = [
            LinearAxiom(0),
            LinearAxiom(1),
            combination(&[(0, 1), (1, 1)]),
            LinearAxiom(2),
            combination(&[(2, 1), (3, 1)]),
        ];
        let limits = TcsLimits::default();
        assert!(matches!(
            verify_cutting_planes_refutation(2, &axioms[..2], &proof[..3], &limits),
            Err(TcsError::InvalidInput(_))
        ));
        assert_eq!(
            verify_cutting_planes_refutation(2, &axioms, &proof, &limits),
            Ok(CuttingPlanesStats { size: 5, rank: 0 }),
        );
    }

    #[test]
    fn cutting_planes_rejects_invalid_indices_divisors_and_axiom_shape() {
        let limits = TcsLimits::default();
        let axioms = [inequality(&[0], 1)];
        for invalid in [
            LinearAxiom(1),
            division(1, 2),
            division(0, 0),
            division(0, -2),
            combination(&[(1, 0)]),
        ] {
            let proof = [LinearAxiom(0), invalid.clone(), LinearAxiom(0)];
            assert!(
                matches!(
                    verify_cutting_planes_refutation(1, &axioms, &proof, &limits),
                    Err(TcsError::InvalidInput(_))
                ),
                "{invalid:?}"
            );
        }
        let malformed = [inequality(&[0], 1), inequality(&[], 1)];
        assert!(matches!(
            verify_cutting_planes_refutation(1, &malformed, &[LinearAxiom(0)], &limits),
            Err(TcsError::InvalidInput(_))
        ));
        assert!(matches!(
            verify_cutting_planes_refutation(1, &axioms, &[], &limits),
            Err(TcsError::InvalidInput(_))
        ));
        assert!(matches!(
            verify_cutting_planes_refutation(
                1,
                &axioms,
                &[LinearAxiom(0), combination(&[])],
                &limits
            ),
            Err(TcsError::InvalidInput(_))
        ));
    }

    #[test]
    fn cutting_planes_counts_only_effective_premises_for_rank() {
        let axioms = [inequality(&[0, 0], 2), inequality(&[2, -2], 2)];
        let proof = [
            LinearAxiom(1),
            division(0, 2),
            LinearAxiom(0),
            combination(&[(1, 0), (2, 2)]),
        ];
        assert_eq!(
            verify_cutting_planes_refutation(2, &axioms, &proof, &TcsLimits::default()),
            Ok(CuttingPlanesStats { size: 4, rank: 0 }),
        );
        assert_eq!(
            verify_cutting_planes_refutation(
                2,
                &axioms,
                &[LinearAxiom(0), division(0, 2)],
                &TcsLimits::default()
            ),
            Ok(CuttingPlanesStats { size: 2, rank: 1 }),
        );
    }

    #[test]
    fn cutting_planes_budgets_dense_rows_and_terminal_scans() {
        let axioms = [inequality(&[0, 0, 0], 1)];
        let proof = [LinearAxiom(0)];
        let entries = TcsLimits {
            max_matrix_entries: 7,
            ..TcsLimits::default()
        };
        let work = TcsLimits {
            max_work: 4,
            ..TcsLimits::default()
        };
        assert_eq!(
            verify_cutting_planes_refutation(3, &axioms, &proof, &entries),
            Err(TcsError::LimitExceeded("matrix entries"))
        );
        assert_eq!(
            verify_cutting_planes_refutation(3, &axioms, &proof, &work),
            Err(TcsError::LimitExceeded("operations"))
        );
        assert!(matches!(
            verify_cutting_planes_refutation(usize::MAX, &axioms, &proof, &TcsLimits::default()),
            Err(TcsError::LimitExceeded(_)),
        ));
    }

    fn inequality(coefficients: &[i64], rhs: i64) -> CuttingPlanesInequality {
        CuttingPlanesInequality {
            coefficients: coefficients.iter().copied().map(BigInt::from).collect(),
            rhs: rhs.into(),
        }
    }

    fn division(line: usize, divisor: i64) -> CuttingPlanesStep {
        CuttingPlanesStep::Divide {
            line,
            divisor: divisor.into(),
        }
    }

    fn combination(terms: &[(usize, i64)]) -> CuttingPlanesStep {
        Combine {
            terms: terms
                .iter()
                .map(|&(line, weight)| (line, weight.into()))
                .collect(),
        }
    }
}
