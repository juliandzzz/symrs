//! Integer affine systems via the certified unimodular Smith transforms.

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Zero};
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormLimits, integer_smith_form_with_limits,
};
use symrs_core::check_cancelled;

use super::{Problem, SolutionBranch, SolutionValue, SolveResult, failure, fresh_symbols};
use crate::{DomainCondition, Expr, Polynomial, RationalFunction};

pub(super) fn is_affine(equations: &[Polynomial]) -> bool {
    equations.iter().all(|p| {
        p.terms()
            .all(|(m, _)| m.iter().map(|&e| u64::from(e)).sum::<u64>() <= 1)
    })
}

pub(super) fn solve(problem: &Problem) -> SolveResult<Vec<SolutionBranch>> {
    let (a, b) = system(problem)?;
    let (s, u, v) =
        integer_smith_form_with_limits(&a, NormalFormLimits::unbounded()).map_err(failure)?;
    let rhs = u.multiply(&b).map_err(failure)?;
    let mut coordinates = Vec::new();
    for row in 0..s.rows() {
        check_cancelled()?;
        let target = &rhs[(row, 0)];
        if row >= s.cols() || s[(row, row)].is_zero() {
            if !target.is_zero() {
                return Ok(Vec::new());
            }
            continue;
        }
        let (value, remainder) = target.div_rem(&s[(row, row)]);
        if !remainder.is_zero() {
            return Ok(Vec::new());
        }
        coordinates.push(Expr::integer(value));
    }
    let occupied = problem.variables.iter().cloned().collect();
    let free_parameters = fresh_symbols(&occupied, "t")
        .take(s.cols() - coordinates.len())
        .collect::<Vec<_>>();
    coordinates.extend(free_parameters.iter().map(|v| Expr::symbol(v.name())));
    let mut branch = SolutionBranch::point(Vec::new());
    branch.dimension = free_parameters.len();
    branch.free_parameters = free_parameters;
    let mut replacements = std::collections::HashMap::new();
    for (row, variable) in problem.variables.iter().enumerate() {
        check_cancelled()?;
        let value = Expr::add(
            coordinates
                .iter()
                .enumerate()
                .filter(|(col, _)| !v[(row, *col)].is_zero())
                .map(|(col, value)| {
                    Expr::mul([Expr::integer(v[(row, col)].clone()), value.clone()])
                }),
        );
        if !problem.inequations.is_empty() {
            replacements.insert(
                variable.clone(),
                RationalFunction::from_expr_algebraic(&value).map_err(failure)?,
            );
        }
        branch
            .assignments
            .push((variable.clone(), SolutionValue::Expression(value)));
    }
    for guard in &problem.inequations {
        let value = RationalFunction::from_polynomial(guard.clone())
            .substitute(&replacements)
            .map_err(failure)?;
        if value.is_zero() {
            return Ok(Vec::new());
        }
        if value.as_rational().is_none() {
            branch
                .conditions
                .push(DomainCondition::NonZero(value.numerator().to_expr()));
        }
    }
    Ok(vec![branch])
}

fn system(problem: &Problem) -> SolveResult<(DenseMatrix<BigInt>, DenseMatrix<BigInt>)> {
    let rows = problem.equations.len();
    let mut a = DenseMatrix::from_fn(rows, problem.variables.len(), |_, _| BigInt::zero())
        .map_err(failure)?;
    let mut b = DenseMatrix::from_fn(rows, 1, |_, _| BigInt::zero()).map_err(failure)?;
    for (row, polynomial) in problem.equations.iter().enumerate() {
        check_cancelled()?;
        let scale = polynomial
            .terms()
            .fold(BigInt::one(), |d, (_, c)| d.lcm(c.denom()));
        for (powers, c) in polynomial.terms() {
            let coefficient = c.numer() * (&scale / c.denom());
            if let Some(axis) = powers.iter().position(|&e| e == 1) {
                let symbol = &polynomial.variables()[axis];
                let col = problem
                    .variables
                    .iter()
                    .position(|s| s == symbol)
                    .expect("declared coordinate");
                a[(row, col)] = coefficient;
            } else {
                b[(row, 0)] = -coefficient;
            }
        }
    }
    Ok((a, b))
}
