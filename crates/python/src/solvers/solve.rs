//! Exact solving behind `Expr.solve`: linear systems, radical roots, and
//! certified real solutions.

use std::cmp::Ordering;

use num_complex::Complex64;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyList, PyString};
use symrs::{
    Expr, ExprView, Polynomial, PolynomialUtilityOutcome, RationalFunction, RealAlgebraic, Symbol,
    coefficient_in_variable, polynomial_in_variable, radical_roots, real_roots,
    solve_polynomial_system, solve_real_polynomial_system_rur,
};

use crate::algebra::rational_ops::AtomProtector;
use crate::core::PyExpr;
use crate::support::symrs_error;

use super::domain::SolveDomain;
use super::roots::RealRoot;
use super::{coerce_equation, try_coerce_equation};

/// One solved value: an exact expression, or a certified real algebraic number.
pub(crate) enum SolutionValue {
    Expression(Expr),
    Real(RealAlgebraic),
}

type Row = Vec<(Symbol, SolutionValue)>;

/// Solves expressions equal to zero or `Eq` objects for the declared variables,
/// normalizing singleton or iterable inputs. `vars` and the historical `variables`
/// keyword are aliases; passing both is an error.
///
/// Real-domain results are exact: structurally real radical expressions stay
/// expressions, and roots whose realness cannot be certified structurally fall
/// back to `RealRoot` certificates. Symbolic radical coefficients are rejected
/// for `domain=Reals` because their realness is branch-dependent.
pub(crate) fn solve_python(
    py: Python<'_>,
    equations: &Bound<'_, PyAny>,
    vars: Option<&Bound<'_, PyAny>>,
    domain: Option<&Bound<'_, PyAny>>,
    variables: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let vars = match (vars, variables) {
        (Some(vars), None) | (None, Some(vars)) => vars,
        (None, None) => return Err(PyTypeError::new_err("solve requires vars")),
        (Some(_), Some(_)) => {
            return Err(PyTypeError::new_err(
                "pass either vars or variables, not both",
            ));
        }
    };
    let expressions = collect_equations(equations)?;
    let declared = collect_variables(vars)?;
    let domain = SolveDomain::from_python(domain)?;
    let rows = match domain {
        SolveDomain::Generic => solve(&expressions, &declared)?
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|(variable, expression)| (variable, SolutionValue::Expression(expression)))
                    .collect()
            })
            .collect(),
        SolveDomain::Reals => solve_with_domain(&expressions, &declared, domain)?,
    };
    let list = PyList::empty(py);
    for row in rows {
        let entry = PyDict::new(py);
        for (variable, value) in row {
            let value: Py<PyAny> = match value {
                SolutionValue::Expression(expression) => {
                    Py::new(py, PyExpr::from_expr(expression))?.into_any()
                }
                SolutionValue::Real(root) => Py::new(
                    py,
                    RealRoot {
                        value: root,
                        multiplicity: None,
                    },
                )?
                .into_any(),
            };
            entry.set_item(PyExpr::from_expr(Expr::symbol(variable.name())), value)?;
        }
        list.append(entry)?;
    }
    Ok(list.into_any().unbind())
}

/// Solves `equations` as zero-valued expressions over the generic domain.
pub(crate) fn solve(
    expressions: &[Expr],
    declared: &[Symbol],
) -> PyResult<Vec<Vec<(Symbol, Expr)>>> {
    let rows = solve_with_domain(expressions, declared, SolveDomain::Generic)?;
    rows.into_iter()
        .map(|row| {
            row.into_iter()
                .map(|(variable, value)| match value {
                    SolutionValue::Expression(expression) => Ok((variable, expression)),
                    SolutionValue::Real(_) => Err(PyValueError::new_err(
                        "internal error: generic solve produced a real-algebraic value",
                    )),
                })
                .collect()
        })
        .collect()
}

/// Solves a zero-dimensional polynomial system over Q.
#[pyfunction]
pub(crate) fn solve_polynomial<'py>(
    py: Python<'py>,
    equations: &Bound<'py, PyAny>,
    variables: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    let mut generators = Vec::new();
    for equation in equations.try_iter()? {
        generators.push(Polynomial::from_expr(&coerce_equation(&equation?)?).map_err(symrs_error)?);
    }
    let mut declared = Vec::new();
    for variable in variables.try_iter()? {
        declared.push(PyExpr::coerce_symbol(&variable?)?);
    }
    let solutions = solve_polynomial_system(&generators, &declared).map_err(symrs_error)?;
    let rows = PyList::empty(py);
    for solution in solutions.solutions() {
        let row = PyDict::new(py);
        for (symbol, value) in declared.iter().zip(solution) {
            row.set_item(
                PyExpr::from_expr(Expr::symbol(symbol.name())),
                PyExpr::from_expr(Expr::from_normalized_rational(value.clone())),
            )?;
        }
        rows.append(row)?;
    }
    Ok(rows.into_any().unbind())
}

/// Solves a linear system with exact rational or rational-parameter coefficients.
///
/// Domain guards involving only parameters (independent of the solved variables)
/// are cleared so expressions returned by `cancel` or parameter division work directly.
#[pyfunction]
pub(crate) fn linsolve<'py>(
    py: Python<'py>,
    equations: &Bound<'py, PyAny>,
    variables: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    let expressions = collect_equations(equations)?;
    let declared = collect_variables(variables)?;
    if declared.is_empty() {
        return Err(PyValueError::new_err(
            "linsolve requires at least one variable",
        ));
    }
    if expressions.is_empty() {
        return Err(PyValueError::new_err(
            "linsolve requires at least one equation",
        ));
    }
    for (index, variable) in declared.iter().enumerate() {
        if declared[..index].contains(variable) {
            return Err(PyValueError::new_err(format!(
                "variable {} declared more than once",
                variable.name()
            )));
        }
    }
    let linear_atoms_are_safe = atoms_are_constant_in(&expressions, &declared);
    let (protected, protector) = AtomProtector::protect_all(&expressions)?;
    if !linear_atoms_are_safe {
        return Err(PyValueError::new_err(
            "linsolve requires linear equations in the declared variables",
        ));
    }
    let stripped = protected
        .iter()
        .map(|expr| strip_parameter_conditions(expr, &declared))
        .collect::<Vec<_>>();
    let rows = match linear_solution(&stripped, &declared)? {
        LinearOutcome::Solutions(rows) => rows
            .into_iter()
            .map(|row| restore_expressions(row, &protector))
            .collect::<PyResult<Vec<_>>>()?,
        LinearOutcome::Inconsistent => Vec::new(),
        LinearOutcome::NotLinear => {
            return Err(PyValueError::new_err(
                "linsolve requires linear equations in the declared variables",
            ));
        }
    };
    let list = PyList::empty(py);
    for row in rows {
        let entry = PyDict::new(py);
        for (variable, value) in row {
            if let SolutionValue::Expression(expression) = value {
                entry.set_item(
                    PyExpr::from_expr(Expr::symbol(variable.name())),
                    PyExpr::from_expr(expression),
                )?;
            }
        }
        list.append(entry)?;
    }
    Ok(list.into_any().unbind())
}

fn strip_parameter_conditions(expression: &Expr, declared: &[Symbol]) -> Expr {
    let all_param_only = expression
        .domain_conditions()
        .iter()
        .all(|cond| match cond {
            symrs::DomainCondition::NonZero(arg) => {
                arg.free_symbols_iter().all(|s| !declared.contains(s))
            }
            symrs::DomainCondition::Predicate { args, .. } => args
                .iter()
                .all(|arg| arg.free_symbols_iter().all(|s| !declared.contains(s))),
        });
    if all_param_only {
        expression.without_conditions()
    } else {
        expression.clone()
    }
}
fn collect_equations(value: &Bound<'_, PyAny>) -> PyResult<Vec<Expr>> {
    if value.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "equations must be an expression, an Eq, or an iterable of either",
        ));
    }
    if let Some(expression) = try_coerce_equation(value)? {
        return Ok(vec![expression]);
    }
    let mut expressions = Vec::new();
    for equation in value.try_iter()? {
        expressions.push(coerce_equation(&equation?)?);
    }
    Ok(expressions)
}

fn collect_variables(value: &Bound<'_, PyAny>) -> PyResult<Vec<Symbol>> {
    if value.is_instance_of::<PyString>() || value.cast::<PyExpr>().is_ok() {
        return Ok(vec![PyExpr::coerce_symbol(value)?]);
    }
    let mut variables = Vec::new();
    for variable in value.try_iter()? {
        variables.push(PyExpr::coerce_symbol(&variable?)?);
    }
    Ok(variables)
}

fn solve_with_domain(
    expressions: &[Expr],
    declared: &[Symbol],
    domain: SolveDomain,
) -> PyResult<Vec<Row>> {
    if declared.is_empty() {
        return Err(PyValueError::new_err(
            "solve requires at least one variable",
        ));
    }
    if expressions.is_empty() {
        return Err(PyValueError::new_err(
            "solve requires at least one equation",
        ));
    }
    for (index, variable) in declared.iter().enumerate() {
        if declared[..index].contains(variable) {
            return Err(PyValueError::new_err(format!(
                "variable {} declared more than once",
                variable.name()
            )));
        }
    }
    let linear_atoms_are_safe = atoms_are_constant_in(expressions, declared);
    let (protected, protector) = AtomProtector::protect_all(expressions)?;
    if !linear_atoms_are_safe {
        return Err(PyValueError::new_err(
            "unsupported system: expected linear or polynomial equations",
        ));
    }
    match linear_solution(&protected, declared)? {
        LinearOutcome::Solutions(rows) => {
            return rows
                .into_iter()
                .map(|row| restore_expressions(row, &protector))
                .collect();
        }
        LinearOutcome::Inconsistent => return Ok(Vec::new()),
        LinearOutcome::NotLinear => {}
    }
    if protected.len() == 1
        && declared.len() == 1
        && let Some(rows) = univariate_solution(&protected[0], &declared[0], domain)?
    {
        return rows
            .into_iter()
            .map(|row| restore_row(row, &protector))
            .collect();
    }
    let solved = match domain {
        SolveDomain::Generic => polynomial_solution(&protected, declared)?,
        SolveDomain::Reals => real_system_solution(&protected, declared)?,
    };
    match solved {
        Some(rows) => rows
            .into_iter()
            .map(|row| restore_row(row, &protector))
            .collect(),
        None => Err(PyValueError::new_err(
            "unsupported system: expected polynomial equations",
        )),
    }
}

fn restore_expressions(row: Vec<(Symbol, Expr)>, protector: &AtomProtector) -> PyResult<Row> {
    row.into_iter()
        .map(|(variable, expression)| {
            Ok((
                variable,
                SolutionValue::Expression(protector.restore(&expression)?),
            ))
        })
        .collect()
}

fn restore_row(row: Row, protector: &AtomProtector) -> PyResult<Row> {
    row.into_iter()
        .map(|(variable, value)| {
            let value = match value {
                SolutionValue::Expression(expression) => {
                    SolutionValue::Expression(protector.restore(&expression)?)
                }
                SolutionValue::Real(root) => SolutionValue::Real(root),
            };
            Ok((variable, value))
        })
        .collect()
}

fn atoms_are_constant_in(expressions: &[Expr], declared: &[Symbol]) -> bool {
    expressions
        .iter()
        .all(|expression| atom_nodes_avoid(expression, declared))
}

fn atom_nodes_avoid(expression: &Expr, declared: &[Symbol]) -> bool {
    match expression.view() {
        ExprView::Function { .. } | ExprView::RationalPow { .. } => expression
            .free_symbols_iter()
            .all(|symbol| !declared.contains(symbol)),
        ExprView::Add(children) | ExprView::Mul(children) => children
            .iter()
            .all(|child| atom_nodes_avoid(child, declared)),
        ExprView::Pow { base, .. } => atom_nodes_avoid(base, declared),
        ExprView::Rational(_) | ExprView::Symbol(_) => true,
    }
}

enum LinearOutcome {
    Solutions(Vec<Vec<(Symbol, Expr)>>),
    Inconsistent,
    NotLinear,
}

fn linear_solution(equations: &[Expr], variables: &[Symbol]) -> PyResult<LinearOutcome> {
    let mut ordered = variables.to_vec();
    ordered.sort();
    let positions = variables
        .iter()
        .map(|variable| {
            ordered
                .iter()
                .position(|candidate| candidate == variable)
                .expect("ordered ring contains every declared variable")
        })
        .collect::<Vec<_>>();
    let mut matrix = Vec::with_capacity(equations.len());
    let mut right_hand_side = Vec::with_capacity(equations.len());
    for equation in equations {
        let Some((row, constant)) = affine_coefficients(equation, &ordered) else {
            return Ok(LinearOutcome::NotLinear);
        };
        matrix.push(row);
        right_hand_side.push(constant.neg());
    }

    let Some(reduced) = reduce_system(matrix, right_hand_side)? else {
        return Ok(LinearOutcome::Inconsistent);
    };
    let free = (0..variables.len())
        .filter(|column| !reduced.pivots.contains(column))
        .collect::<Vec<_>>();
    let mut values: Vec<Option<Expr>> = vec![None; variables.len()];
    for (row, column) in reduced.pivots.iter().enumerate() {
        let mut terms = vec![
            reduced.right_hand_side[row]
                .to_expr()
                .map_err(symrs_error)?,
        ];
        for free_column in &free {
            let coefficient = reduced.matrix[row][*free_column].clone();
            if coefficient.is_zero() {
                continue;
            }
            let coefficient = coefficient.neg().to_expr().map_err(symrs_error)?;
            terms.push(Expr::mul([
                coefficient,
                Expr::symbol(ordered[*free_column].name()),
            ]));
        }
        values[*column] = Some(Expr::add(terms));
    }
    let mut result = Vec::new();
    for (index, variable) in variables.iter().enumerate() {
        if let Some(value) = &values[positions[index]] {
            result.push((variable.clone(), value.clone()));
        }
    }
    Ok(LinearOutcome::Solutions(vec![result]))
}

fn affine_coefficients(
    equation: &Expr,
    variables: &[Symbol],
) -> Option<(Vec<RationalFunction>, RationalFunction)> {
    if !is_unrestricted_polynomial_in(equation, variables) {
        return None;
    }
    let rational = RationalFunction::from_expr_algebraic(equation).ok()?;
    let denominator = rational.denominator();

    let numerator = rational.numerator();
    let columns = numerator
        .variables()
        .iter()
        .map(|symbol| (symbol, variables.binary_search(symbol).ok()))
        .collect::<Vec<_>>();
    let mut row = vec![Vec::new(); variables.len()];
    let mut constant = Vec::new();
    for (powers, coefficient) in numerator.terms() {
        let mut column = None;
        let mut factors = vec![Expr::from_normalized_rational(coefficient.clone())];
        for (&power, &(symbol, index)) in powers.iter().zip(&columns) {
            match (power, index) {
                (0, _) => {}
                (1, Some(index)) if column.is_none() => column = Some(index),
                (_, Some(_)) => return None,
                (_, None) => factors.push(
                    Expr::pow(Expr::symbol(symbol.name()), power)
                        .expect("nonnegative symbol power is defined"),
                ),
            }
        }
        let term = Expr::mul(factors);
        match column {
            Some(index) => row[index].push(term),
            None => constant.push(term),
        }
    }

    let coefficient = |terms: Vec<Expr>| {
        let polynomial = Polynomial::from_expr(&Expr::add(terms))
            .expect("collected monomials form a polynomial");
        RationalFunction::new(polynomial, denominator.clone()).ok()
    };
    Some((
        row.into_iter().map(coefficient).collect::<Option<_>>()?,
        coefficient(constant)?,
    ))
}

fn is_unrestricted_polynomial_in(expression: &Expr, variables: &[Symbol]) -> bool {
    if !expression.domain_conditions().is_empty() {
        return false;
    }
    match expression.view() {
        // A reciprocal must be a parameter coefficient before cancellation across terms.
        ExprView::Pow { exponent, .. } if exponent.is_negative() => {
            RationalFunction::from_expr_algebraic(expression).is_ok_and(|coefficient| {
                [coefficient.numerator(), coefficient.denominator()]
                    .into_iter()
                    .flat_map(Polynomial::variables)
                    .all(|symbol| variables.binary_search(symbol).is_err())
            })
        }
        ExprView::Function { .. } | ExprView::RationalPow { .. } => false,
        _ => expression
            .children()
            .iter()
            .all(|child| is_unrestricted_polynomial_in(child, variables)),
    }
}

struct ReducedSystem {
    matrix: Vec<Vec<RationalFunction>>,
    right_hand_side: Vec<RationalFunction>,
    pivots: Vec<usize>,
}

fn reduce_system(
    mut matrix: Vec<Vec<RationalFunction>>,
    mut right_hand_side: Vec<RationalFunction>,
) -> PyResult<Option<ReducedSystem>> {
    let rows = matrix.len();
    let columns = matrix.first().map(Vec::len).unwrap_or(0);
    let mut pivot_row = 0;
    let mut pivots = Vec::new();
    for column in 0..columns {
        let Some(selected) = (pivot_row..rows).find(|row| !matrix[*row][column].is_zero()) else {
            continue;
        };
        matrix.swap(pivot_row, selected);
        right_hand_side.swap(pivot_row, selected);
        let pivot = matrix[pivot_row][column].clone();
        for entry in matrix[pivot_row].iter_mut() {
            *entry = entry.div(&pivot).map_err(symrs_error)?;
        }
        right_hand_side[pivot_row] = right_hand_side[pivot_row]
            .div(&pivot)
            .map_err(symrs_error)?;
        for row in 0..rows {
            if row == pivot_row || matrix[row][column].is_zero() {
                continue;
            }
            let factor = matrix[row][column].clone();
            for index in 0..columns {
                let scaled = matrix[pivot_row][index].mul(&factor).map_err(symrs_error)?;
                matrix[row][index] = matrix[row][index].sub(&scaled).map_err(symrs_error)?;
            }
            let scaled = right_hand_side[pivot_row]
                .mul(&factor)
                .map_err(symrs_error)?;
            right_hand_side[row] = right_hand_side[row].sub(&scaled).map_err(symrs_error)?;
        }
        pivots.push(column);
        pivot_row += 1;
        if pivot_row == rows {
            break;
        }
    }
    for row in pivot_row..rows {
        if matrix[row].iter().all(RationalFunction::is_zero) && !right_hand_side[row].is_zero() {
            return Ok(None);
        }
    }
    Ok(Some(ReducedSystem {
        matrix,
        right_hand_side,
        pivots,
    }))
}

fn univariate_solution(
    expression: &Expr,
    variable: &Symbol,
    domain: SolveDomain,
) -> PyResult<Option<Vec<Row>>> {
    let degree = match polynomial_in_variable(expression, variable) {
        PolynomialUtilityOutcome::Value(Some(degree)) => degree,
        PolynomialUtilityOutcome::Value(None) => return Ok(Some(vec![Vec::new()])),
        PolynomialUtilityOutcome::NotPolynomial | PolynomialUtilityOutcome::Unsupported(_) => {
            return Ok(None);
        }
    };
    let Some(coefficients) = coefficients_in(expression, variable, degree) else {
        return Ok(None);
    };
    let roots = radical_roots(&coefficients);
    match domain {
        SolveDomain::Generic => {
            let Some(roots) = roots else {
                return Ok(None);
            };
            Ok(Some(expression_rows(
                roots.into_iter().map(|(root, _)| root).collect(),
                variable,
            )))
        }
        SolveDomain::Reals => {
            let rational_coefficients = coefficients
                .iter()
                .all(|coefficient| coefficient.as_rational().is_some());
            if !rational_coefficients {
                let Some(roots) = roots else {
                    return Ok(None);
                };
                let mut real = Vec::new();
                for (root, _) in roots {
                    match structurally_real(&root) {
                        Some(true) => real.push(root),
                        Some(false) => {}
                        None => {
                            return Err(PyValueError::new_err(
                                "domain=Reals cannot certify symbolic radical roots",
                            ));
                        }
                    }
                }
                return Ok(Some(expression_rows(real, variable)));
            }
            let Ok(polynomial) = Polynomial::from_expr(expression) else {
                return Ok(None);
            };
            let isolated = real_roots(&polynomial).map_err(symrs_error)?;
            if isolated.is_empty() {
                return Ok(Some(Vec::new()));
            }
            if let Some(roots) = roots {
                let mut real = Vec::new();
                let mut decided = true;
                for (root, _) in roots {
                    match structurally_real(&root) {
                        Some(true) => real.push(root),
                        Some(false) => {}
                        None => {
                            decided = false;
                            break;
                        }
                    }
                }
                if decided && real.len() == isolated.len() {
                    return Ok(Some(expression_rows(real, variable)));
                }
            }
            Ok(Some(real_rows(isolated, variable)))
        }
    }
}

fn coefficients_in(expression: &Expr, variable: &Symbol, degree: u32) -> Option<Vec<Expr>> {
    (0..=degree)
        .map(
            |power| match coefficient_in_variable(expression, variable, power) {
                PolynomialUtilityOutcome::Value(coefficient) => Some(coefficient),
                _ => None,
            },
        )
        .collect()
}

fn expression_rows(mut roots: Vec<Expr>, variable: &Symbol) -> Vec<Row> {
    roots.sort_by(|left, right| {
        match (radical_approximation(left), radical_approximation(right)) {
            (Some(left), Some(right)) => compare_complex(left, right),
            _ => Ordering::Equal,
        }
    });
    roots
        .into_iter()
        .map(|root| vec![(variable.clone(), SolutionValue::Expression(root))])
        .collect()
}

fn real_rows(roots: Vec<RealAlgebraic>, variable: &Symbol) -> Vec<Row> {
    roots
        .into_iter()
        .map(|root| {
            let value = rational_expression(&root)
                .map_or(SolutionValue::Real(root), SolutionValue::Expression);
            vec![(variable.clone(), value)]
        })
        .collect()
}

/// Classifies an exact radical expression as real without numerical evidence.
///
/// `Some(true)` and `Some(false)` are structural proofs. `None` means the
/// expression mixes symbolic or branch-dependent heads whose realness cannot be
/// decided without assumptions.
fn structurally_real(expression: &Expr) -> Option<bool> {
    match expression.view() {
        ExprView::Rational(_) => Some(true),
        ExprView::Symbol(symbol) if symbol.name() == "I" => Some(false),
        ExprView::Symbol(_) => None,
        ExprView::Add(terms) => count_complex(terms),
        ExprView::Mul(factors) => count_complex(factors),
        ExprView::Pow { base, exponent } => match structurally_real(base) {
            Some(true) => Some(true),
            Some(false) if exponent.is_odd() => Some(false),
            Some(false) | None => None,
        },
        ExprView::RationalPow { base, exponent } => {
            if structurally_real(base) != Some(true) {
                return None;
            }
            let value = base.as_rational()?;
            if value.is_negative() {
                Some(exponent.denom().is_odd())
            } else {
                Some(true)
            }
        }
        ExprView::Function { function, args } => match function.name() {
            "I" => Some(false),
            "sqrt" => {
                let argument = args.first()?;
                if structurally_real(argument) != Some(true) {
                    return None;
                }
                argument.as_rational().map(|value| !value.is_negative())
            }
            _ => None,
        },
    }
}

fn count_complex(expressions: &[Expr]) -> Option<bool> {
    let mut complex = 0;
    for expression in expressions {
        match structurally_real(expression) {
            Some(true) => {}
            Some(false) => complex += 1,
            None => return None,
        }
    }
    match complex {
        0 => Some(true),
        1 => Some(false),
        _ => None,
    }
}

fn polynomial_solution(expressions: &[Expr], variables: &[Symbol]) -> PyResult<Option<Vec<Row>>> {
    let Some(generators) = polynomial_generators(expressions)? else {
        return Ok(None);
    };
    let generators = nonzero_generators(generators);
    if generators.is_empty() {
        return Ok(Some(vec![Vec::new()]));
    }
    let solutions = solve_polynomial_system(&generators, variables).map_err(symrs_error)?;
    Ok(Some(
        solutions
            .solutions()
            .iter()
            .map(|row| {
                variables
                    .iter()
                    .zip(row)
                    .map(|(variable, value)| {
                        (
                            variable.clone(),
                            SolutionValue::Expression(Expr::from_normalized_rational(
                                value.clone(),
                            )),
                        )
                    })
                    .collect()
            })
            .collect(),
    ))
}

fn real_system_solution(expressions: &[Expr], variables: &[Symbol]) -> PyResult<Option<Vec<Row>>> {
    let Some(generators) = polynomial_generators(expressions)? else {
        return Ok(None);
    };
    let generators = nonzero_generators(generators);
    if generators.is_empty() {
        return Ok(Some(vec![Vec::new()]));
    }
    let solutions =
        solve_real_polynomial_system_rur(&generators, variables).map_err(symrs_error)?;
    Ok(Some(
        solutions
            .solutions()
            .iter()
            .map(|row| {
                variables
                    .iter()
                    .zip(row)
                    .map(|(variable, root)| {
                        let value = rational_expression(root)
                            .map_or(SolutionValue::Real(root.clone()), SolutionValue::Expression);
                        (variable.clone(), value)
                    })
                    .collect()
            })
            .collect(),
    ))
}

fn polynomial_generators(expressions: &[Expr]) -> PyResult<Option<Vec<Polynomial>>> {
    let mut generators = Vec::with_capacity(expressions.len());
    for expression in expressions {
        let Ok(polynomial) = Polynomial::from_expr(expression) else {
            return Ok(None);
        };
        generators.push(polynomial);
    }
    Ok(Some(generators))
}

fn nonzero_generators(generators: Vec<Polynomial>) -> Vec<Polynomial> {
    generators
        .into_iter()
        .filter(|polynomial| !polynomial.is_zero())
        .collect()
}

fn rational_expression(root: &RealAlgebraic) -> Option<Expr> {
    if root.is_zero() {
        return Some(Expr::integer(0));
    }
    let mut constant = BigRational::zero();
    let mut linear = BigRational::zero();
    let mut degree = 0;
    for (exponents, coefficient) in root.defining_polynomial().terms() {
        if exponents.len() != 1 {
            return None;
        }
        match exponents[0] {
            0 => constant = coefficient.clone(),
            1 => linear = coefficient.clone(),
            _ => return None,
        }
        degree = degree.max(exponents[0]);
    }
    if degree != 1 || linear.is_zero() {
        return None;
    }
    Some(Expr::from_normalized_rational(-constant / linear))
}

fn radical_approximation(expression: &Expr) -> Option<Complex64> {
    match expression.view() {
        ExprView::Rational(value) => value.to_f64().map(|value| Complex64::new(value, 0.0)),
        ExprView::Symbol(symbol) if symbol.name() == "I" => Some(Complex64::new(0.0, 1.0)),
        ExprView::Symbol(_) => None,
        ExprView::Add(terms) => {
            let mut sum = Complex64::new(0.0, 0.0);
            for term in terms {
                sum += radical_approximation(term)?;
            }
            Some(sum)
        }
        ExprView::Mul(factors) => {
            let mut product = Complex64::new(1.0, 0.0);
            for factor in factors {
                product *= radical_approximation(factor)?;
            }
            Some(product)
        }
        ExprView::Pow { base, exponent } => {
            Some(radical_approximation(base)?.powi(exponent.to_i32()?))
        }
        ExprView::RationalPow { base, exponent } => {
            Some(real_rational_power(radical_approximation(base)?, exponent))
        }
        ExprView::Function { function, args } => match function.name() {
            "I" => Some(Complex64::new(0.0, 1.0)),
            "sqrt" => Some(radical_approximation(args.first()?)?.sqrt()),
            "principal_power" => {
                let base = radical_approximation(args.first()?)?;
                let exponent = radical_approximation(args.get(1)?)?.re;
                Some(base.powf(exponent))
            }
            _ => None,
        },
    }
}

fn real_rational_power(base: Complex64, exponent: &BigRational) -> Complex64 {
    let Some(value) = exponent.to_f64() else {
        return Complex64::new(f64::NAN, f64::NAN);
    };
    if base.im == 0.0 && base.re < 0.0 && exponent.denom().is_odd() {
        let magnitude = (-base.re).powf(value);
        return if exponent.numer().is_odd() {
            Complex64::new(-magnitude, 0.0)
        } else {
            Complex64::new(magnitude, 0.0)
        };
    }
    base.powf(value)
}

fn compare_complex(left: Complex64, right: Complex64) -> Ordering {
    left.re
        .total_cmp(&right.re)
        .then_with(|| left.im.total_cmp(&right.im))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_solution_keeps_exact_parameter_coefficients_and_declared_order() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let a = Expr::symbol("a");
        let equations = [
            Expr::add([Expr::mul([a.clone(), x]), y.clone(), Expr::integer(-1)]),
            Expr::add([y, Expr::integer(-2)]),
        ];
        let x_symbol = Symbol::new("x");
        let y_symbol = Symbol::new("y");
        let LinearOutcome::Solutions(rows) =
            linear_solution(&equations, &[y_symbol.clone(), x_symbol.clone()]).unwrap()
        else {
            panic!("expected a linear solution");
        };
        assert_eq!(
            rows,
            vec![vec![
                (y_symbol, Expr::integer(2)),
                (
                    x_symbol,
                    Expr::mul([Expr::integer(-1), Expr::pow(a, -1).unwrap()])
                ),
            ]],
        );
    }

    #[test]
    fn affine_coefficients_group_terms_over_the_parameter_field() {
        let x = Expr::symbol("x");
        let a = Expr::symbol("a");
        let a_inverse = Expr::pow(a.clone(), -1).unwrap();
        let equation = Expr::add([
            Expr::mul([x.clone(), Expr::add([x.clone(), a.clone()])]),
            Expr::mul([Expr::integer(-1), Expr::pow(x.clone(), 2).unwrap()]),
            Expr::mul([x, a_inverse.clone()]),
            Expr::integer(-1),
        ])
        .without_conditions();
        let (row, constant) = affine_coefficients(&equation, &[Symbol::new("x")]).unwrap();
        let coefficient = Expr::add([a, a_inverse]);
        assert_eq!(
            row,
            vec![RationalFunction::from_expr_algebraic(&coefficient).unwrap()],
        );
        assert_eq!(constant.to_expr().unwrap(), Expr::integer(-1));
    }

    #[test]
    fn linear_solution_rejects_nonlinear_nonpolynomial_and_guarded_equations() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let a = Expr::symbol("a");
        let variables = [Symbol::new("x"), Symbol::new("y")];
        let canceled_quotient = Expr::mul([
            Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-1)]),
            Expr::pow(Expr::add([x.clone(), Expr::integer(-1)]), -1).unwrap(),
        ])
        .without_conditions();
        for equation in [
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::mul([x.clone(), y]),
            Expr::pow(x.clone(), -1).unwrap().without_conditions(),
            canceled_quotient,
            Expr::mul([x, Expr::pow(a, -1).unwrap()]),
        ] {
            assert!(matches!(
                linear_solution(&[equation], &variables).unwrap(),
                LinearOutcome::NotLinear,
            ));
        }
    }
}
