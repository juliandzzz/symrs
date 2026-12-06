//! Exact solving behind `Expr.solve`: rational equations, radical roots, and
//! certified real solutions.

pub(crate) mod semialgebraic;

use std::cmp::Ordering;
use std::collections::HashMap;

use num_complex::Complex64;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyList, PyString};
use symrs::math::solving::{
    algebraic_roots::algebraic_roots,
    real_polynomial_solver::real_quadratic_branches,
    real_rur::{solve_algebraic_polynomial_system, solve_distinct_real_polynomial_system},
};
use symrs::math::transcendental_solver::{
    SymbolicSet, TranscendentalSolveError, solve_transcendental_with_assumptions,
};
use symrs::{
    Assumptions, DomainCondition, Expr, ExprError, ExprView, Polynomial, PolynomialUtilityOutcome,
    PredicateDecision, RationalFunction, RationalFunctionError, RealAlgebraic, Symbol,
    coefficient_in_variable, polynomial_in_variable, radical_roots, real_roots,
    solve_polynomial_system, substitute,
};
use symrs_algebra::AlgExtElem;

use crate::algebra::rational_ops::AtomProtector;
use crate::core::PyExpr;
use crate::core::assumptions::{
    SolveAssumptions, parameter_assumptions, strip_symbol_declarations,
    strip_symbol_declarations_for,
};
use crate::support::symrs_error;

use super::domain::SolveDomain;
use super::roots::RealRoot;
use super::{coerce_equation, try_coerce_equation};

/// A solution value in expression, number-field, or real-isolation form.
pub(crate) enum SolutionValue {
    Expression(Expr),
    Algebraic(AlgExtElem),
    Real(RealAlgebraic),
}

type Row = Vec<(Symbol, SolutionValue)>;

/// Solves expressions equal to zero or `Eq` objects for the declared variables,
/// normalizing singleton or iterable inputs. `vars` and the historical `variables`
/// keyword are aliases; passing both is an error. Over the default complex domain,
/// rational polynomial roots are exact even when there is no radical presentation.
///
/// Real-domain results are exact: structurally real radical expressions stay
/// expressions, and roots whose realness cannot be certified structurally fall
/// back to `RealRoot` certificates. Symbolic radical coefficients are rejected
/// for `domain=Reals` because their realness is branch-dependent. A real quadratic
/// graph can contain free coordinates guarded by the discriminant.
pub(crate) fn solve_python(
    py: Python<'_>,
    equations: &Bound<'_, PyAny>,
    vars: Option<&Bound<'_, PyAny>>,
    domain: Option<&Bound<'_, PyAny>>,
    variables: Option<&Bound<'_, PyAny>>,
    as_dict: bool,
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
    let keys = collect_solve_keys(vars)?;
    let variables = keys
        .iter()
        .map(PyExpr::coerce_expr)
        .collect::<PyResult<Vec<_>>>()?;
    let declared: Vec<_> = variables
        .iter()
        .map(|value| value.as_symbol().unwrap().clone())
        .collect();
    let keys: HashMap<_, _> = declared.iter().zip(keys).collect();
    let domain = SolveDomain::from_python(domain)?;
    let assumptions = SolveAssumptions::new(expressions.iter().chain(&variables))?;
    let rows = solve_candidates(py, &expressions, &declared, domain)?;
    tracing::debug!(target: "symrs::solve", equations = expressions.len(), vars = declared.len(), candidates = rows.len(), "solve_candidates");
    let list = PyList::empty(py);
    for row in rows {
        let Some(row) = restrict_assumptions(row, &assumptions)? else {
            continue;
        };
        if as_dict {
            let entry = PyDict::new(py);
            for (variable, value) in row {
                let value = solution_value_to_py(py, value)?;
                entry.set_item(&keys[&variable], value)?;
            }
            list.append(entry)?;
        } else if declared.len() == 1 {
            if let Some((_, value)) = row.into_iter().next() {
                list.append(solution_value_to_py(py, value)?)?;
            }
        } else {
            let mut map: HashMap<Symbol, Py<PyAny>> = HashMap::with_capacity(row.len());
            for (variable, value) in row {
                map.insert(variable, solution_value_to_py(py, value)?);
            }
            let mut ordered = Vec::with_capacity(declared.len());
            for variable in &declared {
                if let Some(value) = map.remove(variable) {
                    ordered.push(value);
                }
            }
            list.append(pyo3::types::PyTuple::new(py, ordered)?)?;
        }
    }
    Ok(list.into_any().unbind())
}

fn solution_value_to_py(py: Python<'_>, value: SolutionValue) -> PyResult<Py<PyAny>> {
    match value {
        SolutionValue::Expression(expression) => {
            Ok(Py::new(py, PyExpr::from_expr(expression))?.into_any())
        }
        SolutionValue::Algebraic(root) => {
            Ok(Py::new(py, PyExpr::from_expr(root.to_expr()))?.into_any())
        }
        SolutionValue::Real(root) => Ok(Py::new(
            py,
            RealRoot {
                value: root,
                multiplicity: None,
            },
        )?
        .into_any()),
    }
}

fn collect_solve_keys<'py>(value: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let single = value.is_instance_of::<PyString>() || value.cast::<PyExpr>().is_ok();
    let values = if single {
        vec![value.clone()]
    } else {
        value.try_iter()?.collect::<PyResult<Vec<_>>>()?
    };
    values
        .into_iter()
        .map(|value| {
            let symbol = PyExpr::coerce_symbol(&value)?;
            if value.is_instance_of::<PyString>() {
                Ok(
                    Bound::new(value.py(), PyExpr::from_expr(Expr::symbol(symbol.name())))?
                        .into_any(),
                )
            } else {
                Ok(value)
            }
        })
        .collect()
}

fn solve_candidates(
    py: Python<'_>,
    expressions: &[Expr],
    declared: &[Symbol],
    domain: SolveDomain,
) -> PyResult<Vec<Row>> {
    let stripped: Vec<_> = expressions.iter().map(strip_symbol_declarations).collect();
    match py.detach(|| solve_with_domain(&stripped, declared, domain)) {
        Err(error) if error.is_instance_of::<PyValueError>(py) => {
            let ([expression], [variable]) = (expressions, declared) else {
                return Err(error);
            };
            let assumptions = parameter_assumptions(expression, variable)?;
            let expression = strip_symbol_declarations_for(expression, variable);
            match py.detach(|| {
                solve_transcendental_with_assumptions(&expression, variable, &assumptions)
            }) {
                Ok(SymbolicSet::Empty) => Ok(Vec::new()),
                Ok(SymbolicSet::Finite(values)) => Ok(values
                    .into_iter()
                    .map(|value| vec![(variable.clone(), SolutionValue::Expression(value))])
                    .collect()),
                Ok(_) => Err(PyValueError::new_err(
                    "solve cannot return an infinite solution set; use solveset(eq, var)",
                )),
                Err(
                    TranscendentalSolveError::UnsupportedEquation
                    | TranscendentalSolveError::UnsupportedPolynomial,
                ) => Err(error),
                Err(error @ TranscendentalSolveError::ResourceLimit) => {
                    Err(PyOverflowError::new_err(error.to_string()))
                }
                Err(error @ TranscendentalSolveError::UndeterminedDomain) => {
                    Err(symrs_error(error))
                }
            }
        }
        result => result,
    }
}

fn restrict_assumptions(mut row: Row, assumptions: &SolveAssumptions) -> PyResult<Option<Row>> {
    for (variable, value) in &mut row {
        match value {
            SolutionValue::Expression(expression) => {
                let Some(simplified) =
                    assumptions.simplify_candidate(variable, expression.clone())?
                else {
                    return Ok(None);
                };
                *expression = simplified;
            }
            SolutionValue::Algebraic(root) => {
                let Some(simplified) = assumptions.simplify_candidate(variable, root.to_expr())?
                else {
                    return Ok(None);
                };
                *value = SolutionValue::Expression(simplified);
            }
            SolutionValue::Real(root) => {
                let accepted = if let Some(exact) = rational_expression(root) {
                    assumptions.simplify_candidate(variable, exact)?.is_some()
                } else {
                    assumptions.accepts_real_root(variable, || {
                        let zero = RealAlgebraic::from_rational(BigRational::zero())
                            .map_err(symrs_error)?;
                        root.compare(&zero).map_err(symrs_error)
                    })?
                };
                if !accepted {
                    return Ok(None);
                }
            }
        }
    }
    Ok(Some(row))
}

/// Solves `equations` as zero-valued expressions over the generic domain.
#[cfg(test)]
fn solve(expressions: &[Expr], declared: &[Symbol]) -> PyResult<Vec<Vec<(Symbol, Expr)>>> {
    let rows = solve_with_domain(expressions, declared, SolveDomain::Generic)?;
    rows.into_iter()
        .map(|row| {
            row.into_iter()
                .map(|(variable, value)| match value {
                    SolutionValue::Expression(expression) => Ok((variable, expression)),
                    SolutionValue::Algebraic(root) => Ok((variable, root.to_expr())),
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
    let (protected, protector) = AtomProtector::protect_all(&expressions, &declared)?;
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
    let values = expressions
        .iter()
        .map(Expr::without_conditions)
        .collect::<Vec<_>>();
    if !atoms_are_constant_in(&values, declared) {
        return Err(PyValueError::new_err(
            "unsupported system: expected rational equations in the declared variables",
        ));
    }
    let (protected, protector) = AtomProtector::protect_all(&values, declared)?;
    let mut conditions = Vec::new();
    let mut numerators = Vec::with_capacity(protected.len());
    for expression in &protected {
        let rational = match RationalFunction::from_expr_algebraic(expression) {
            Ok(rational) => rational,
            Err(RationalFunctionError::ZeroDenominator) => return Ok(Vec::new()),
            Err(error) => return Err(symrs_error(error)),
        };
        conditions.extend(expression.domain_conditions().iter().cloned());
        if !rational.denominator().variables().is_empty() {
            conditions.push(DomainCondition::NonZero(rational.denominator().to_expr()));
        }
        numerators.push(rational.numerator().clone());
    }

    // Algebraic normalization removes poles from the value but not from the source domain.
    let conditions = protector
        .restore(&Expr::integer(0).with_conditions(conditions))?
        .with_conditions(
            expressions
                .iter()
                .flat_map(Expr::domain_conditions)
                .cloned(),
        );
    let mut solutions = Vec::new();
    for row in polynomial_candidates(numerators, declared, domain)? {
        let row = restore_row(row, &protector)?;
        if let Some(row) = restrict_row(row, declared, &conditions)? {
            solutions.push(row);
        }
    }
    Ok(solutions)
}

fn polynomial_candidates(
    mut numerators: Vec<Polynomial>,
    declared: &[Symbol],
    domain: SolveDomain,
) -> PyResult<Vec<Row>> {
    let expressions = numerators
        .iter()
        .map(Polynomial::to_expr)
        .collect::<Vec<_>>();
    match linear_solution(&expressions, declared)? {
        LinearOutcome::Solutions(rows) => {
            return Ok(rows
                .into_iter()
                .map(|row| {
                    row.into_iter()
                        .map(|(variable, value)| (variable, SolutionValue::Expression(value)))
                        .collect()
                })
                .collect());
        }
        LinearOutcome::Inconsistent => return Ok(Vec::new()),
        LinearOutcome::NotLinear => {}
    }
    if numerators.len() == 1
        && declared.len() == 1
        && let Some(rows) =
            univariate_solution(&expressions[0], &numerators[0], &declared[0], domain)?
    {
        return Ok(rows);
    }
    numerators.retain(|polynomial| !polynomial.is_zero());
    if matches!(domain, SolveDomain::Reals)
        && declared.len() > 1
        && let [polynomial] = numerators.as_slice()
        && polynomial
            .variables()
            .iter()
            .all(|symbol| declared.contains(symbol))
        && let Some(rows) = real_quadratic_family(polynomial, declared)?
    {
        return Ok(rows);
    }
    match domain {
        SolveDomain::Generic => algebraic_system_solution(&numerators, declared),
        SolveDomain::Reals => real_system_solution(&numerators, declared),
    }
}

fn real_quadratic_family(
    polynomial: &Polynomial,
    declared: &[Symbol],
) -> PyResult<Option<Vec<Row>>> {
    for pivot in declared.iter().rev() {
        let Some(branches) = real_quadratic_branches(polynomial, pivot).map_err(symrs_error)?
        else {
            continue;
        };
        return Ok(Some(
            branches
                .into_iter()
                .map(|branch| {
                    declared
                        .iter()
                        .map(|variable| {
                            let value = if variable == pivot {
                                branch.clone()
                            } else {
                                Expr::symbol(variable.name())
                            };
                            (variable.clone(), SolutionValue::Expression(value))
                        })
                        .collect()
                })
                .collect(),
        ));
    }
    Ok(None)
}

fn restrict_row(mut row: Row, declared: &[Symbol], conditions: &Expr) -> PyResult<Option<Row>> {
    if conditions.domain_conditions().is_empty() {
        return Ok(Some(row));
    }
    let mut replacements = HashMap::new();
    let mut algebraic = HashMap::new();
    let mut extensions = HashMap::new();
    for (symbol, value) in &row {
        match value {
            SolutionValue::Expression(value) => {
                replacements.insert(Expr::symbol(symbol.name()), value.clone());
            }
            SolutionValue::Algebraic(root) => {
                replacements.insert(Expr::symbol(symbol.name()), root.to_expr());
                extensions.insert(symbol, root);
            }
            SolutionValue::Real(root) => {
                algebraic.insert(symbol, root);
            }
        }
    }
    let mut unresolved = Vec::new();
    for condition in conditions.domain_conditions() {
        if let DomainCondition::NonZero(value) = condition
            && let Some(nonzero) = extension_nonzero(value, &extensions)?
        {
            if !nonzero {
                return Ok(None);
            }
        } else {
            unresolved.push(condition.clone());
        }
    }
    let guard = Expr::integer(0).with_conditions(unresolved);
    let specialized = match substitute(&guard, &replacements) {
        Ok(specialized) => specialized,
        Err(ExprError::UndefinedZeroPower | ExprError::NegativeBaseEvenDenominator) => {
            return Ok(None);
        }
        Err(error) => return Err(symrs_error(error)),
    };
    let assumptions = Assumptions::default();
    let mut residual = Vec::new();
    for condition in specialized.domain_conditions() {
        match assumptions.decide_domain_condition(condition) {
            PredicateDecision::True => continue,
            PredicateDecision::False => return Ok(None),
            PredicateDecision::Unknown => {}
        }
        if let DomainCondition::NonZero(value) = condition
            && let Some(nonzero) = algebraic_nonzero(value, &algebraic)?
        {
            if !nonzero {
                return Ok(None);
            }
        } else {
            residual.push(condition.clone());
        }
    }
    if residual.is_empty() {
        return Ok(Some(row));
    }
    if !algebraic.is_empty() {
        return Err(PyValueError::new_err(
            "cannot represent unresolved domain conditions on certified real roots",
        ));
    }
    if row.is_empty() {
        // An empty assignment cannot carry restrictions on an otherwise free system.
        row.extend(declared.iter().map(|symbol| {
            (
                symbol.clone(),
                SolutionValue::Expression(Expr::symbol(symbol.name())),
            )
        }));
    }
    for (_, value) in &mut row {
        let expression = match value {
            SolutionValue::Expression(expression) => expression.clone(),
            SolutionValue::Algebraic(root) => root.to_expr(),
            SolutionValue::Real(_) => {
                unreachable!("unresolved real algebraic guards were rejected")
            }
        };
        *value = SolutionValue::Expression(expression.with_conditions(residual.iter().cloned()));
    }
    Ok(Some(row))
}

fn extension_nonzero(
    value: &Expr,
    values: &HashMap<&Symbol, &AlgExtElem>,
) -> PyResult<Option<bool>> {
    let Some(coordinate) = values.values().next() else {
        return Ok(None);
    };
    if value
        .free_symbols_iter()
        .any(|symbol| !values.contains_key(symbol))
    {
        return Ok(None);
    }
    let field = coordinate.field();
    let rational = match RationalFunction::from_expr_algebraic(value) {
        Ok(rational) => rational,
        Err(RationalFunctionError::UnsupportedExpression(_)) => return Ok(None),
        Err(RationalFunctionError::ZeroDenominator) => return Ok(Some(false)),
        Err(error) => return Err(symrs_error(error)),
    };
    let evaluate = |polynomial: &Polynomial| -> PyResult<AlgExtElem> {
        let mut sum = field.zero();
        for (powers, coefficient) in polynomial.terms() {
            let mut term = field.from_rational(coefficient.clone());
            for (symbol, &power) in polynomial.variables().iter().zip(powers) {
                if power > 0 {
                    let factor = values[symbol].pow(i64::from(power)).map_err(symrs_error)?;
                    term = term.mul(&factor).map_err(symrs_error)?;
                }
            }
            sum = sum.add(&term).map_err(symrs_error)?;
        }
        Ok(sum)
    };
    Ok(Some(
        !evaluate(rational.numerator())?.is_zero() && !evaluate(rational.denominator())?.is_zero(),
    ))
}

fn algebraic_nonzero(
    value: &Expr,
    algebraic: &HashMap<&Symbol, &RealAlgebraic>,
) -> PyResult<Option<bool>> {
    if algebraic.is_empty()
        || value
            .free_symbols_iter()
            .any(|s| !algebraic.contains_key(s))
    {
        return Ok(None);
    }
    let rational = match RationalFunction::from_expr_algebraic(value) {
        Ok(rational) => rational,
        Err(RationalFunctionError::UnsupportedExpression(_)) => return Ok(None),
        Err(RationalFunctionError::ZeroDenominator) => return Ok(Some(false)),
        Err(error) => return Err(symrs_error(error)),
    };
    Ok(Some(
        !evaluate_algebraic_polynomial(rational.numerator(), algebraic)?.is_zero()
            && !evaluate_algebraic_polynomial(rational.denominator(), algebraic)?.is_zero(),
    ))
}

fn evaluate_algebraic_polynomial(
    polynomial: &Polynomial,
    values: &HashMap<&Symbol, &RealAlgebraic>,
) -> PyResult<RealAlgebraic> {
    let mut sum = RealAlgebraic::from_rational(BigRational::zero()).map_err(symrs_error)?;
    for (exponents, coefficient) in polynomial.terms() {
        let mut term = RealAlgebraic::from_rational(coefficient.clone()).map_err(symrs_error)?;
        for (symbol, mut exponent) in polynomial.variables().iter().zip(exponents.iter().copied()) {
            if exponent == 0 {
                continue;
            }
            let mut factor = values[symbol].clone();
            loop {
                if exponent & 1 == 1 {
                    term = term.multiply(&factor).map_err(symrs_error)?;
                }
                exponent >>= 1;
                if exponent == 0 {
                    break;
                }
                factor = factor.multiply(&factor).map_err(symrs_error)?;
            }
        }
        sum = sum.add(&term).map_err(symrs_error)?;
    }
    Ok(sum)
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
                SolutionValue::Algebraic(root) => SolutionValue::Algebraic(root),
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
    polynomial: &Polynomial,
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
    let rational = polynomial
        .variables()
        .iter()
        .all(|symbol| symbol == variable);
    if matches!(domain, SolveDomain::Generic) && rational && degree > 4 {
        return Ok(Some(algebraic_root_rows(polynomial, variable)?));
    }
    let Some(coefficients) = coefficients_in(expression, variable, degree) else {
        return Ok(None);
    };
    let roots = radical_roots(&coefficients);
    match domain {
        SolveDomain::Generic => {
            if let Some(roots) = roots {
                return Ok(Some(expression_rows(
                    roots.into_iter().map(|(root, _)| root).collect(),
                    variable,
                )));
            }
            if !rational {
                return Ok(None);
            }
            Ok(Some(algebraic_root_rows(polynomial, variable)?))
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
            let isolated = real_roots(polynomial).map_err(symrs_error)?;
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

fn algebraic_root_rows(polynomial: &Polynomial, variable: &Symbol) -> PyResult<Vec<Row>> {
    Ok(algebraic_roots(polynomial, variable)
        .map_err(symrs_error)?
        .into_iter()
        .map(|root| vec![(variable.clone(), SolutionValue::Algebraic(root))])
        .collect())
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

fn algebraic_system_solution(
    generators: &[Polynomial],
    variables: &[Symbol],
) -> PyResult<Vec<Row>> {
    let solutions =
        solve_algebraic_polynomial_system(generators, variables).map_err(symrs_error)?;
    Ok(solutions
        .into_iter()
        .map(|row| {
            variables
                .iter()
                .cloned()
                .zip(row.into_iter().map(SolutionValue::Algebraic))
                .collect()
        })
        .collect())
}

fn real_system_solution(generators: &[Polynomial], variables: &[Symbol]) -> PyResult<Vec<Row>> {
    let solutions =
        solve_distinct_real_polynomial_system(generators, variables).map_err(symrs_error)?;
    Ok(solutions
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
        .collect())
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
    fn real_circle_is_a_pair_of_guarded_graphs_with_a_free_coordinate() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let equation = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::pow(y, 2).unwrap(),
            Expr::integer(-1),
        ]);
        let declared = [Symbol::new("x"), Symbol::new("y")];
        let rows = solve_with_domain(&[equation], &declared, SolveDomain::Reals).unwrap();
        assert_eq!(rows.len(), 2);
        let mut values = Vec::new();
        for row in rows {
            assert!(matches!(&row[0].1, SolutionValue::Expression(value) if value == &x));
            let SolutionValue::Expression(value) = &row[1].1 else {
                panic!("expected a graph")
            };
            assert!(value.domain_conditions().iter().any(|condition| {
                matches!(condition, DomainCondition::Predicate { name, .. } if name.as_ref() == "symrs::math::real_nonnegative")
            }));
            let at = |n| substitute(value, &HashMap::from([(x.clone(), Expr::integer(n))]));
            values.push(at(0).unwrap().without_conditions());
            assert_eq!(at(1).unwrap().without_conditions(), Expr::integer(0));
            assert!(at(2).is_err());
        }
        assert!(values.contains(&Expr::integer(1)));
        assert!(values.contains(&Expr::integer(-1)));
    }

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

    #[test]
    fn solve_rational_derivative_preserves_the_parameter_pole() {
        let w = Symbol::new("w");
        let rho = Expr::symbol("rho");
        let argument = Expr::symbol(w.name());
        let expression = Expr::add([
            argument.clone(),
            Expr::mul([rho.clone(), Expr::pow(argument, -1).unwrap()]),
        ]);
        let derivative = symrs::differentiate(&expression, &w).unwrap();
        let rows = solve(&[derivative], &[w]).unwrap();
        let sqrt = Expr::apply("principal_power", [rho, Expr::rational(1, 2).unwrap()]);
        let expected = [sqrt.clone(), Expr::mul([Expr::integer(-1), sqrt])];
        assert_eq!(rows.len(), 2);
        for expected in expected {
            assert!(rows.iter().any(|row| {
                let value = &row[0].1;
                value.without_conditions() == expected
                    && value.domain_conditions().iter().any(|condition| {
                        matches!(condition, DomainCondition::NonZero(argument)
                            if !argument.free_symbols_iter().any(|s| s.name() == "w"))
                    })
            }));
        }
    }

    #[test]
    fn solve_rational_equations_excludes_poles_cancelled_at_either_stage() {
        let x = Symbol::new("x");
        let quotient = symrs::parse_mathematica("(x^2 - 1)/(x - 1)").unwrap();
        assert_eq!(
            solve(&[quotient], std::slice::from_ref(&x)).unwrap(),
            vec![vec![(x.clone(), Expr::integer(-1))]],
        );

        let already_cancelled = symrs::parse_mathematica("(x/x)*x").unwrap();
        assert!(solve(&[already_cancelled], &[x]).unwrap().is_empty());
    }

    #[test]
    fn solve_rational_equation_keeps_guards_out_of_opaque_parameter_values() {
        let x = Symbol::new("x");
        let parameter = Expr::apply("f", [Expr::symbol("a")]);
        let equation = symrs::parse_mathematica("(x/x)*f[a] + x").unwrap();
        let rows = solve(&[equation], std::slice::from_ref(&x)).unwrap();
        let [row] = rows.as_slice() else {
            panic!("expected one solution row");
        };
        let [(_, value)] = row.as_slice() else {
            panic!("expected one assigned value");
        };
        assert_eq!(
            value.without_conditions(),
            Expr::mul([Expr::integer(-1), parameter])
        );
        assert!(!value.contains_symbol(&x));
        assert!(
            value
                .domain_conditions()
                .iter()
                .any(|guard| matches!(guard, DomainCondition::NonZero(_)))
        );
    }

    #[test]
    fn solve_rational_system_filters_poles_using_the_entire_assignment() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let equations = [
            symrs::parse_mathematica("(x^2 - 1)/(x + 2)").unwrap(),
            symrs::parse_mathematica("(y - x)/(y - 1)").unwrap(),
        ];
        assert_eq!(
            solve(&equations, &[y.clone(), x.clone()]).unwrap(),
            vec![vec![(y, Expr::integer(-1)), (x, Expr::integer(-1))]],
        );
    }

    #[test]
    fn solve_rational_identity_carries_its_domain_on_free_variables() {
        let x = Symbol::new("x");
        let argument = Expr::symbol(x.name());
        let identity = symrs::parse_mathematica("x/x - 1").unwrap();
        let expected = argument.with_domain_condition(DomainCondition::NonZero(argument.clone()));
        assert_eq!(
            solve(&[identity], std::slice::from_ref(&x)).unwrap(),
            vec![vec![(x, expected)]]
        );
    }

    #[test]
    fn generic_dispatch_does_not_drop_nonrational_polynomial_roots() {
        let x = Expr::symbol("x");
        let x5 = Expr::pow(x.clone(), 5).unwrap();
        let quintic = Expr::add([
            x5.clone(),
            Expr::mul([Expr::integer(-1), x]),
            Expr::integer(-1),
        ]);
        let unity = Expr::add([x5, Expr::integer(-1)]);
        let variables = [Symbol::new("x")];
        for polynomial in [quintic, unity] {
            assert_eq!(solve(&[polynomial], &variables).unwrap().len(), 5);
        }
    }

    #[test]
    fn generic_dispatch_checks_nonlinear_poles_in_the_common_number_field() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let quadratic = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-2)]);
        let diagonal = Expr::add([y.clone(), Expr::mul([Expr::integer(-1), x.clone()])]);
        let variables = [Symbol::new("x"), Symbol::new("y")];
        let rows = solve(&[quadratic.clone(), diagonal.clone()], &variables).unwrap();
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|row| row[0].1 == row[1].1));
        let equation = quadratic.with_domain_condition(DomainCondition::NonZero(diagonal.clone()));
        assert!(solve(&[equation, diagonal], &variables).unwrap().is_empty());
    }

    #[test]
    fn solve_rational_equation_checks_denominators_at_certified_real_roots() {
        let x = Symbol::new("x");
        let equations = [symrs::parse_mathematica("(x^5 - 2)/x").unwrap()];
        let rows = solve_with_domain(&equations, &[x], SolveDomain::Reals).unwrap();
        assert!(
            matches!(rows.as_slice(), [row] if matches!(row.as_slice(), [(_, SolutionValue::Real(root))] if !root.is_zero()))
        );
    }
}
