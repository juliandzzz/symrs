//! Lower matrix predicates to rational polynomial signs and verify them on realized matrices.

use std::{cmp::Ordering, fmt};

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::SymbolicMatrixError;
use symrs::{Expr, Polynomial, Symbol, SymbolicExprMatrix, real_geometry::formula::PolyConstraint};
use symrs_verify::smt::{RelationOp, SmtFormula};

use super::MatrixWitnessError;

#[derive(Clone, Debug)]
pub(super) enum Predicate {
    Rank(usize),
    PrincipalMinor {
        indices: Vec<usize>,
        relation: RelationOp,
        bound: BigRational,
    },
    OperatorNorm {
        relation: RelationOp,
        bound: BigRational,
    },
}

impl Predicate {
    pub(super) fn lower(
        &self,
        matrix: &SymbolicExprMatrix,
    ) -> Result<SmtFormula, MatrixWitnessError> {
        match self {
            Self::Rank(rank) => rank_formula(matrix, *rank),
            Self::PrincipalMinor {
                indices,
                relation,
                bound,
            } => {
                if matrix.rows() != matrix.columns()
                    || indices.is_empty()
                    || indices
                        .iter()
                        .enumerate()
                        .any(|(i, index)| *index >= matrix.rows() || indices[..i].contains(index))
                {
                    return Err(MatrixWitnessError::PrincipalMinorIndices);
                }
                atom(&minor(matrix, indices, indices)?, *relation, bound)
            }
            Self::OperatorNorm { relation, bound } => norm_formula(matrix, *relation, bound),
        }
    }

    pub(super) fn holds(&self, matrix: &SymbolicExprMatrix) -> Result<bool, MatrixWitnessError> {
        match self {
            Self::Rank(rank) => Ok(matrix.rank()? == *rank),
            Self::PrincipalMinor {
                indices,
                relation,
                bound,
            } => {
                let value = minor(matrix, indices, indices)?;
                let rational = value
                    .as_rational()
                    .ok_or(MatrixWitnessError::InvalidCandidate)?;
                Ok(relation.holds(rational.cmp(bound)))
            }
            Self::OperatorNorm { relation, bound } => {
                Ok(relation.holds(norm_order(matrix, bound)?))
            }
        }
    }
}

impl fmt::Display for Predicate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rank(rank) => write!(f, "rank == {rank}"),
            Self::PrincipalMinor {
                indices,
                relation,
                bound,
            } => {
                write!(f, "principal minor {indices:?} {relation} {bound}")
            }
            Self::OperatorNorm { relation, bound } => write!(f, "operator norm {relation} {bound}"),
        }
    }
}

fn rank_formula(
    matrix: &SymbolicExprMatrix,
    rank: usize,
) -> Result<SmtFormula, MatrixWitnessError> {
    let max_rank = matrix.rows().min(matrix.columns());
    if rank > max_rank {
        return Ok(SmtFormula::False);
    }
    let lower = if rank == 0 {
        SmtFormula::True
    } else {
        SmtFormula::or_all(rank_minors(matrix, rank, RelationOp::Ne)?)
    };
    Ok(SmtFormula::and_all(
        rank_minors(matrix, rank + 1, RelationOp::Eq)?
            .into_iter()
            .chain([lower]),
    ))
}

fn rank_minors(
    matrix: &SymbolicExprMatrix,
    order: usize,
    relation: RelationOp,
) -> Result<Vec<SmtFormula>, MatrixWitnessError> {
    let columns: Vec<_> = (1..(1 << matrix.columns()))
        .filter_map(|mask| {
            let columns = subset(matrix.columns(), mask);
            (columns.len() == order).then_some(columns)
        })
        .collect();
    let mut atoms = Vec::new();
    for rows in (1..(1 << matrix.rows())).map(|mask| subset(matrix.rows(), mask)) {
        if rows.len() == order {
            for cols in &columns {
                atoms.push(atom(
                    &minor(matrix, &rows, cols)?,
                    relation,
                    &BigRational::zero(),
                )?);
            }
        }
    }
    Ok(atoms)
}

fn norm_formula(
    matrix: &SymbolicExprMatrix,
    relation: RelationOp,
    bound: &BigRational,
) -> Result<SmtFormula, MatrixWitnessError> {
    if bound.is_negative() {
        return Ok(if relation.holds(Ordering::Greater) {
            SmtFormula::True
        } else {
            SmtFormula::False
        });
    }
    if bound.is_zero() {
        return Ok(match relation {
            RelationOp::Lt => SmtFormula::False,
            RelationOp::Ge => SmtFormula::True,
            _ => {
                let atoms = matrix
                    .iter_stored()
                    .map(|(_, _, entry)| atom(entry, RelationOp::Eq, bound))
                    .collect::<Result<Vec<_>, _>>()?;
                let zero = SmtFormula::and_all(atoms);
                if matches!(relation, RelationOp::Eq | RelationOp::Le) {
                    zero
                } else {
                    !zero
                }
            }
        });
    }
    let slack = gram_slack(matrix, bound)?;
    let all = (1 << slack.rows()) - 1;
    let mut atoms = Vec::new();
    if matches!(relation, RelationOp::Lt | RelationOp::Ge) {
        // Sylvester’s strict criterion needs only leading principal minors.
        for order in 1..=slack.rows() {
            let indices: Vec<_> = (0..order).collect();
            atoms.push(atom(
                &minor(&slack, &indices, &indices)?,
                RelationOp::Gt,
                &BigRational::zero(),
            )?);
        }
    } else {
        // Non-strict positivity requires all principal minors, not just leading ones.
        for mask in 1..=all {
            let indices = subset(slack.rows(), mask);
            let sign = if mask == all && matches!(relation, RelationOp::Eq | RelationOp::Ne) {
                RelationOp::Eq
            } else {
                RelationOp::Ge
            };
            atoms.push(atom(
                &minor(&slack, &indices, &indices)?,
                sign,
                &BigRational::zero(),
            )?);
        }
    }
    let formula = SmtFormula::and_all(atoms);
    Ok(
        if matches!(relation, RelationOp::Ge | RelationOp::Gt | RelationOp::Ne) {
            !formula
        } else {
            formula
        },
    )
}

fn norm_order(
    matrix: &SymbolicExprMatrix,
    bound: &BigRational,
) -> Result<Ordering, MatrixWitnessError> {
    if bound.is_negative() {
        return Ok(Ordering::Greater);
    }
    let slack = gram_slack(matrix, bound)?;
    let charpoly = slack.characteristic_polynomial(&Symbol::new("__witness_lambda"))?;
    let polynomial = Polynomial::from_expr(&charpoly)?;
    // det(t I + slack) has only real roots. A negative coefficient is equivalent
    // to a positive root: if the coefficients are nonnegative the polynomial is
    // positive for t>0, while nonpositive roots imply nonnegative coefficients.
    if polynomial.terms().any(|(powers, coefficient)| {
        let negate = (slack.rows() - powers[0] as usize) % 2 == 1;
        coefficient.is_negative() != negate
    }) {
        return Ok(Ordering::Greater);
    }
    Ok(if polynomial.terms().any(|(powers, _)| powers[0] == 0) {
        Ordering::Less
    } else {
        Ordering::Equal
    })
}

fn gram_slack(
    matrix: &SymbolicExprMatrix,
    bound: &BigRational,
) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
    let transpose = matrix.transpose()?;
    let gram = if matrix.rows() < matrix.columns() {
        matrix.mul(&transpose)?
    } else {
        transpose.mul(matrix)?
    };
    let size = gram.rows();
    let square = Expr::from_normalized_rational(bound * bound);
    let diagonal = (0..size).map(|i| (i, i, square.clone()));
    let negative_gram = gram
        .iter_stored()
        .map(|(i, j, entry)| (i, j, Expr::mul([Expr::integer(-1), entry.clone()])));
    SymbolicExprMatrix::from_triplets(size, size, diagonal.chain(negative_gram))
}

fn minor(
    matrix: &SymbolicExprMatrix,
    rows: &[usize],
    cols: &[usize],
) -> Result<Expr, SymbolicMatrixError> {
    let entries = rows.iter().enumerate().flat_map(|(i, &row)| {
        cols.iter()
            .enumerate()
            .filter_map(move |(j, &col)| matrix.get(row, col).map(|entry| (i, j, entry.clone())))
    });
    SymbolicExprMatrix::from_triplets(rows.len(), cols.len(), entries)?.determinant()
}

fn subset(extent: usize, mask: usize) -> Vec<usize> {
    (0..extent)
        .filter(|index| (mask & (1 << index)) != 0)
        .collect()
}

fn atom(
    lhs: &Expr,
    relation: RelationOp,
    bound: &BigRational,
) -> Result<SmtFormula, MatrixWitnessError> {
    let rhs = Expr::from_normalized_rational(bound.clone());
    let (polynomial, relation) = PolyConstraint::between_expr(lhs, &rhs, relation)?.into_parts();
    Ok(SmtFormula::atom(polynomial, relation))
}
