//! Exact Hessian certificates and polynomial gradient inversion.

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs_algebra::linear::{exact_field::FieldError, exact_ldl, normal_forms::DenseMatrix};
use symrs_core::{Expr, ExprView, Symbol};

use super::{ConvexError, ConvexLimits, ConvexResource, dot, fresh, square, subtract, symbols};
use crate::math::analysis::calculus::differentiate;
use crate::math::solving::real_geometry::formula::RealFormula;
use crate::math::vector_calculus::hessian;
use crate::math::{SymbolicExprMatrix, simplify_full};

/// Decides global positive semidefiniteness of the Hessian of a total rational polynomial.
pub fn hessian_is_psd(
    expression: &Expr,
    variables: &[Symbol],
    limits: ConvexLimits,
) -> Result<bool, ConvexError> {
    limits.coordinates(variables.len(), variables.iter().cloned())?;
    limits.expression(expression, variables)?;
    validate_polynomial(expression, limits)?;
    certified_hessian(expression, variables, &BigRational::zero(), limits)
}

/// Decides whether a total rational polynomial is globally μ-strongly convex.
pub fn is_strongly_convex(
    expression: &Expr,
    variables: &[Symbol],
    modulus: &BigRational,
    limits: ConvexLimits,
) -> Result<bool, ConvexError> {
    limits.coordinates(variables.len(), variables.iter().cloned())?;
    limits.expression(expression, variables)?;
    limits.rational(modulus)?;
    if !modulus.is_positive() {
        return Err(ConvexError::NonPositiveParameter);
    }
    validate_polynomial(expression, limits)?;
    certified_hessian(expression, variables, modulus, limits)
}

pub(super) fn validate_polynomial(
    expression: &Expr,
    limits: ConvexLimits,
) -> Result<usize, ConvexError> {
    if expression
        .subexprs()
        .any(|node| !node.domain_conditions().is_empty())
    {
        return Err(ConvexError::UnsupportedExpression);
    }
    degree(expression, limits.max_degree)
}

pub(super) fn certified_hessian(
    expression: &Expr,
    variables: &[Symbol],
    modulus: &BigRational,
    limits: ConvexLimits,
) -> Result<bool, ConvexError> {
    let hessian = hessian(expression, variables)?;
    let shifted = |i: usize, j: usize| {
        let entry = hessian[(i, j)].clone();
        simplify_full(
            &if i == j {
                subtract(entry, Expr::from_normalized_rational(modulus.clone()))
            } else {
                entry
            },
            None,
        )
    };
    let mut entries = Vec::with_capacity(variables.len());
    for i in 0..variables.len() {
        symrs_core::check_cancelled()?;
        entries.push(
            (0..variables.len())
                .map(|j| shifted(i, j))
                .collect::<Vec<_>>(),
        );
    }
    if let Some(matrix) = entries
        .iter()
        .flatten()
        .map(|entry| entry.as_rational().cloned())
        .collect::<Option<Vec<_>>>()
    {
        let matrix = DenseMatrix::new(variables.len(), variables.len(), matrix)
            .map_err(|_| ConvexError::Dimension)?;
        return exact_ldl::is_positive_semidefinite(&BigRational::zero(), &matrix).map_err(
            |error| match error {
                FieldError::Cancelled(e) => ConvexError::Cancelled(e),
                FieldError::Shape(_) => ConvexError::Dimension,
                FieldError::NonUnit => ConvexError::InvalidRational,
                FieldError::Arithmetic(never) => match never {},
            },
        );
    }
    if entries.iter().enumerate().all(|(i, row)| {
        row.iter()
            .enumerate()
            .all(|(j, entry)| i == j || entry.is_zero())
    }) {
        for (i, row) in entries.iter().enumerate() {
            symrs_core::check_cancelled()?;
            if !nonnegative_everywhere(&row[i], limits)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    let direction = symbols(&fresh(variables.iter().cloned(), variables.len()));
    let quadratic = dot(
        &direction,
        &entries
            .iter()
            .map(|row| dot(row, &direction))
            .collect::<Vec<_>>(),
    );
    nonnegative_everywhere(&quadratic, limits)
}

pub(super) fn gradient(expression: &Expr, variables: &[Symbol]) -> Result<Vec<Expr>, ConvexError> {
    variables
        .iter()
        .map(|variable| {
            symrs_core::check_cancelled()?;
            Ok(simplify_full(&differentiate(expression, variable)?, None))
        })
        .collect()
}

/// Solves Qx = b on b ∈ im Q by extending Q invertibly along its kernel.
pub(super) fn invert_quadratic(
    matrix: &SymbolicExprMatrix,
    rhs: &[Expr],
    limits: ConvexLimits,
) -> Result<(Vec<Expr>, RealFormula), ConvexError> {
    let kernel = matrix.nullspace_with_limits(limits.matrix)?;
    let basis: Vec<Vec<_>> = kernel
        .iter()
        .map(|column| (0..column.rows()).map(|i| column[(i, 0)].clone()).collect())
        .collect();
    let domain = RealFormula::and_all(
        basis
            .iter()
            .map(|column| RealFormula::expr_eq(&dot(column, rhs), &Expr::integer(0)))
            .collect::<Result<Vec<_>, _>>()?,
    );
    let extended = if basis.is_empty() {
        matrix.clone()
    } else {
        let rows: Vec<Vec<_>> =
            (0..rhs.len())
                .map(|i| {
                    symrs_core::check_cancelled()?;
                    Ok((0..rhs.len())
                        .map(|j| {
                            Expr::add(std::iter::once(matrix[(i, j)].clone()).chain(
                                basis.iter().map(|column| {
                                    Expr::mul([column[i].clone(), column[j].clone()])
                                }),
                            ))
                        })
                        .collect())
                })
                .collect::<Result<_, ConvexError>>()?;
        SymbolicExprMatrix::from_rows_with_limits(rows, limits.matrix)?
    };
    let rhs = SymbolicExprMatrix::from_triplets_with_limits(
        rhs.len(),
        1,
        rhs.iter().cloned().enumerate().map(|(i, e)| (i, 0, e)),
        limits.matrix,
    )?;
    let solution = extended.solve_with_limits(&rhs, limits.matrix)?;
    Ok((
        (0..solution.rows())
            .map(|i| solution[(i, 0)].clone())
            .collect(),
        domain,
    ))
}

pub(super) fn sum_squares(expressions: &[Expr]) -> Expr {
    Expr::add(expressions.iter().cloned().map(square))
}

fn degree(expression: &Expr, limit: usize) -> Result<usize, ConvexError> {
    let overflow = || ConvexError::ResourceLimit(ConvexResource::Degree);
    super::fold_expression(
        expression,
        |node, mut degrees: std::vec::Drain<'_, usize>| {
            let degree = match node.view() {
                ExprView::Rational(_) => 0,
                ExprView::Symbol(_) => 1,
                ExprView::Add(_) => degrees.max().unwrap_or(0),
                ExprView::Mul(_) => degrees
                    .try_fold(0usize, usize::checked_add)
                    .ok_or_else(overflow)?,
                ExprView::Pow { exponent, .. } if !exponent.is_negative() => {
                    let exponent = exponent.to_usize().ok_or_else(overflow)?;
                    degrees
                        .next()
                        .expect("power has a base")
                        .checked_mul(exponent)
                        .ok_or_else(overflow)?
                }
                _ => return Err(ConvexError::UnsupportedExpression),
            };
            if degree > limit {
                return Err(overflow());
            }
            Ok(degree)
        },
    )
}

fn nonnegative_everywhere(expression: &Expr, limits: ConvexLimits) -> Result<bool, ConvexError> {
    let formula = RealFormula::expr_ge(expression, &Expr::integer(0))?;
    let closed = formula
        .free_variables()
        .into_iter()
        .fold(formula, |formula, variable| {
            RealFormula::forall(variable, formula)
        });
    Ok(closed.decide_with_limits(limits.cad)?.is_true())
}
