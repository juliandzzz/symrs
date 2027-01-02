//! Exact solving behind `Expr.solve`: rational equations, radical roots, and
//! certified real solutions.
use std::cmp::Ordering;
use std::collections::HashMap;

use crate::math::solving::{
    algebraic_roots::algebraic_roots,
    real_polynomial_solver::real_quadratic_branches,
    real_rur::{
        algebraic_roots::Presentation, solve_algebraic_system, solve_algebraic_system_with,
    },
};
use crate::math::transcendental_solver::{
    SymbolicSet, TranscendentalSolveError, TranscendentalSolveOptions, solve_transcendental_with,
};
use crate::math::{
    PolynomialUtilityOutcome, PredicateDecision, RationalFunctionError, polynomial_in_variable,
    radical_roots,
};
use crate::{
    Assumptions, DomainCondition, Expr, ExprError, ExprView, Polynomial, RationalFunction,
    RealAlgebraic, Symbol, real_roots, substitute,
};
use num_complex::Complex64;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs_algebra::linear::exact_field::rref_augmented_with;
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_algebra::{AlgExtElem, RationalFunctionField, ideal::AlgebraicCoefficients};

use super::{SolveError, SolveResult, roots::coefficients_in};
use crate::math::declarations::{
    SolveAssumptions, parameter_assumptions, strip_symbol_declarations,
    strip_symbol_declarations_for,
};
use crate::math::simplify::ExprFieldBridge;

/// The exact domain a solve request is restricted to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SolveDomain {
    /// Generic exact solving: real and complex solutions are both allowed.
    Generic,
    /// Restrict the solution set to real values.
    Reals,
}

/// A solution value in expression, number-field, or real-isolation form.
pub enum SolutionValue {
    Expression(Expr),
    Algebraic(AlgExtElem),
    Real(RealAlgebraic),
}

pub type Row = Vec<(Symbol, SolutionValue)>;

/// Solve zero-valued equations, honoring domain guards and symbol declarations.
pub fn solve_equations(
    expressions: &[Expr],
    variables: &[Expr],
    domain: SolveDomain,
) -> SolveResult<Vec<Row>> {
    let declared = variables
        .iter()
        .map(|variable| {
            variable
                .as_symbol()
                .cloned()
                .ok_or_else(|| SolveError::invalid("expected a symbol"))
        })
        .collect::<SolveResult<Vec<_>>>()?;
    let assumptions = SolveAssumptions::new(expressions.iter().chain(variables))?;
    let rows = solve_candidates(expressions, &declared, domain)?;
    tracing::debug!(target: "symrs::solve", equations = expressions.len(), vars = declared.len(), candidates = rows.len(), "solve_candidates");
    let mut accepted = Vec::with_capacity(rows.len());
    for row in rows {
        crate::check_cancelled()?;
        if let Some(row) = restrict_assumptions(row, &assumptions)? {
            accepted.push(row);
        }
    }
    Ok(accepted)
}

/// Solve for rational tuples of a zero-dimensional algebraic-coefficient system.
pub fn solve_polynomial_equations(
    expressions: &[Expr],
    declared: &[Symbol],
) -> SolveResult<crate::math::PolynomialSolutionSet> {
    crate::math::solving::polynomial_solver::solve_rational_points(expressions, declared)
        .map_err(SolveError::invalid)
}

/// Solves a linear system with exact rational or rational-parameter coefficients.
///
/// Domain guards involving only parameters (independent of the solved variables)
/// are cleared so expressions returned by `cancel` or parameter division work directly.
pub fn solve_linear(
    expressions: &[Expr],
    declared: &[Symbol],
) -> SolveResult<Vec<Vec<(Symbol, Expr)>>> {
    validate_system("linsolve", expressions, declared)?;
    if !atoms_are_constant_in(expressions, declared) {
        return Err(SolveError::invalid(
            "linsolve requires linear equations in the declared variables",
        ));
    }
    let mut protector = ExprFieldBridge::default();
    let protected = protector.protect_many(expressions, declared)?;
    let stripped = protected
        .iter()
        .map(|expr| strip_parameter_conditions(expr, declared))
        .collect::<Vec<_>>();
    match linear_solution(&stripped, declared)? {
        LinearOutcome::Solutions(rows) => rows
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|(variable, expression)| {
                        Ok((variable, protector.restore_expr(&expression)?))
                    })
                    .collect()
            })
            .collect(),
        LinearOutcome::Inconsistent => Ok(Vec::new()),
        LinearOutcome::NotLinear => Err(SolveError::invalid(
            "linsolve requires linear equations in the declared variables",
        )),
    }
}

fn validate_system(solver: &str, expressions: &[Expr], declared: &[Symbol]) -> SolveResult<()> {
    crate::check_cancelled()?;
    if declared.is_empty() {
        return Err(SolveError::invalid(format!(
            "{solver} requires at least one variable"
        )));
    }
    if expressions.is_empty() {
        return Err(SolveError::invalid(format!(
            "{solver} requires at least one equation"
        )));
    }
    let mut seen = std::collections::HashSet::with_capacity(declared.len());
    for variable in declared {
        crate::check_cancelled()?;
        if !seen.insert(variable) {
            return Err(SolveError::invalid(format!(
                "variable {} declared more than once",
                variable.name()
            )));
        }
    }
    Ok(())
}

fn solve_candidates(
    expressions: &[Expr],
    declared: &[Symbol],
    domain: SolveDomain,
) -> SolveResult<Vec<Row>> {
    let stripped: Vec<_> = expressions.iter().map(strip_symbol_declarations).collect();
    match solve_with_domain(&stripped, declared, domain) {
        Err(error @ (SolveError::Invalid(_) | SolveError::Bridge(_))) => {
            crate::check_cancelled()?;
            let ([expression], [variable]) = (expressions, declared) else {
                return Err(error);
            };
            let assumptions = parameter_assumptions(expression, variable)?;
            let expression = strip_symbol_declarations_for(expression, variable);
            match solve_transcendental_with(
                &expression,
                variable,
                TranscendentalSolveOptions::new().with_assumptions(&assumptions),
            ) {
                Ok(SymbolicSet::Empty) => Ok(Vec::new()),
                Ok(SymbolicSet::Finite(values)) => Ok(values
                    .into_iter()
                    .map(|value| vec![(variable.clone(), SolutionValue::Expression(value))])
                    .collect()),
                Ok(_) => Err(SolveError::invalid(
                    "solve cannot return an infinite solution set; use solveset(eq, var)",
                )),
                Err(
                    TranscendentalSolveError::UnsupportedEquation
                    | TranscendentalSolveError::UnsupportedPolynomial,
                ) => Err(error),
                Err(error @ TranscendentalSolveError::ResourceLimit) => {
                    Err(SolveError::limit(error))
                }
                Err(
                    error @ (TranscendentalSolveError::UndeterminedDomain
                    | TranscendentalSolveError::Cancelled(_)),
                ) => Err(SolveError::invalid(error)),
            }
        }
        result => result,
    }
}

fn restrict_assumptions(mut row: Row, assumptions: &SolveAssumptions) -> SolveResult<Option<Row>> {
    for (variable, value) in &mut row {
        crate::check_cancelled()?;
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
                    assumptions.accepts_real_root(variable, root)?
                };
                if !accepted {
                    return Ok(None);
                }
            }
        }
    }
    Ok(Some(row))
}

fn strip_parameter_conditions(expression: &Expr, declared: &[Symbol]) -> Expr {
    let all_param_only = expression
        .domain_conditions()
        .iter()
        .all(|cond| match cond {
            crate::DomainCondition::NonZero(arg) => {
                arg.free_symbols_iter().all(|s| !declared.contains(s))
            }
            crate::DomainCondition::Predicate { args, .. } => args
                .iter()
                .all(|arg| arg.free_symbols_iter().all(|s| !declared.contains(s))),
        });
    if all_param_only {
        expression.without_conditions()
    } else {
        expression.clone()
    }
}

fn solve_with_domain(
    expressions: &[Expr],
    declared: &[Symbol],
    domain: SolveDomain,
) -> SolveResult<Vec<Row>> {
    validate_system("solve", expressions, declared)?;
    let values = expressions
        .iter()
        .map(Expr::without_conditions)
        .collect::<Vec<_>>();
    if !atoms_are_constant_in(&values, declared) {
        return Err(SolveError::invalid(
            "unsupported system: expected rational equations in the declared variables",
        ));
    }
    if declared.len() > 1
        && values
            .iter()
            .flat_map(Expr::free_symbols_iter)
            .all(|s| declared.contains(s))
    {
        match domain {
            SolveDomain::Reals => {
                if let Some(rows) = super::roots::algebraic_real_system(expressions, declared)? {
                    return Ok(real_system_rows(rows, declared));
                }
            }
            SolveDomain::Generic => {
                let field = AlgebraicCoefficients::discover(expressions, declared)
                    .map_err(SolveError::invalid)?;
                if field.generator_expr().is_some() {
                    return embedded_system(expressions, declared, &field);
                }
            }
        }
    }
    let mut protector = ExprFieldBridge::default();
    let protected = protector.protect_many(&values, declared)?;
    let mut conditions = Vec::new();
    let mut numerators = Vec::with_capacity(protected.len());
    for expression in &protected {
        crate::check_cancelled()?;
        let rational = match RationalFunction::from_expr_algebraic(expression) {
            Ok(rational) => rational,
            Err(RationalFunctionError::ZeroDenominator) => return Ok(Vec::new()),
            Err(error) => return Err(SolveError::invalid(error)),
        };
        conditions.extend(expression.domain_conditions().iter().cloned());
        if !rational.denominator().variables().is_empty() {
            conditions.push(DomainCondition::NonZero(rational.denominator().to_expr()));
        }
        numerators.push(rational.numerator().clone());
    }

    // Algebraic normalization removes poles from the value but not from the source domain.
    let conditions = protector
        .restore_expr(&Expr::integer(0).with_conditions(conditions))?
        .with_conditions(
            expressions
                .iter()
                .flat_map(Expr::domain_conditions)
                .cloned(),
        );
    let mut solutions = Vec::new();
    for row in polynomial_candidates(numerators, declared, domain)? {
        crate::check_cancelled()?;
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
) -> SolveResult<Vec<Row>> {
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
) -> SolveResult<Option<Vec<Row>>> {
    for pivot in declared.iter().rev() {
        crate::check_cancelled()?;
        let Some(branches) =
            real_quadratic_branches(polynomial, pivot).map_err(SolveError::invalid)?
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

fn restrict_row(mut row: Row, declared: &[Symbol], conditions: &Expr) -> SolveResult<Option<Row>> {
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
        crate::check_cancelled()?;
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
        Err(error) => return Err(SolveError::invalid(error)),
    };
    let assumptions = Assumptions::default();
    let mut residual = Vec::new();
    for condition in specialized.domain_conditions() {
        crate::check_cancelled()?;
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
        return Err(SolveError::invalid(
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
) -> SolveResult<Option<bool>> {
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
        Err(error) => return Err(SolveError::invalid(error)),
    };
    let evaluate = |polynomial: &Polynomial| -> SolveResult<AlgExtElem> {
        let mut sum = field.zero();
        for (powers, coefficient) in polynomial.terms() {
            crate::check_cancelled()?;
            let mut term = field.from_rational(coefficient.clone());
            for (symbol, &power) in polynomial.variables().iter().zip(powers) {
                if power > 0 {
                    let factor = values[symbol]
                        .pow(i64::from(power))
                        .map_err(SolveError::invalid)?;
                    term = term.mul(&factor).map_err(SolveError::invalid)?;
                }
            }
            sum = sum.add(&term).map_err(SolveError::invalid)?;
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
) -> SolveResult<Option<bool>> {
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
        Err(error) => return Err(SolveError::invalid(error)),
    };
    Ok(Some(
        !evaluate_algebraic_polynomial(rational.numerator(), algebraic)?.is_zero()
            && !evaluate_algebraic_polynomial(rational.denominator(), algebraic)?.is_zero(),
    ))
}

fn evaluate_algebraic_polynomial(
    polynomial: &Polynomial,
    values: &HashMap<&Symbol, &RealAlgebraic>,
) -> SolveResult<RealAlgebraic> {
    let mut sum = RealAlgebraic::from_rational(BigRational::zero()).map_err(SolveError::invalid)?;
    for (exponents, coefficient) in polynomial.terms() {
        crate::check_cancelled()?;
        let mut term =
            RealAlgebraic::from_rational(coefficient.clone()).map_err(SolveError::invalid)?;
        for (symbol, mut exponent) in polynomial.variables().iter().zip(exponents.iter().copied()) {
            if exponent == 0 {
                continue;
            }
            let mut factor = values[symbol].clone();
            loop {
                if exponent & 1 == 1 {
                    term = term.multiply(&factor).map_err(SolveError::invalid)?;
                }
                exponent >>= 1;
                if exponent == 0 {
                    break;
                }
                factor = factor.multiply(&factor).map_err(SolveError::invalid)?;
            }
        }
        sum = sum.add(&term).map_err(SolveError::invalid)?;
    }
    Ok(sum)
}

fn restore_row(row: Row, protector: &ExprFieldBridge) -> SolveResult<Row> {
    row.into_iter()
        .map(|(variable, value)| {
            let value = match value {
                SolutionValue::Expression(expression) => {
                    SolutionValue::Expression(protector.restore_expr(&expression)?)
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

fn linear_solution(equations: &[Expr], variables: &[Symbol]) -> SolveResult<LinearOutcome> {
    let mut ordered = variables.to_vec();
    ordered.sort();
    let positions = variables
        .iter()
        .map(|variable| {
            ordered
                .binary_search(variable)
                .expect("ordered ring contains every declared variable")
        })
        .collect::<Vec<_>>();
    let columns = ordered.len();
    let mut entries = Vec::new();
    for equation in equations {
        crate::check_cancelled()?;
        let Some((row, constant)) = affine_coefficients(equation, &ordered) else {
            return Ok(LinearOutcome::NotLinear);
        };
        entries.extend(row);
        entries.push(constant.neg());
    }

    let augmented = DenseMatrix::new(
        equations.len(),
        columns
            .checked_add(1)
            .ok_or_else(|| SolveError::limit("too many columns"))?,
        entries,
    )
    .map_err(SolveError::invalid)?;
    let reduced = rref_augmented_with(&RationalFunctionField, augmented, columns)
        .map_err(SolveError::invalid)?;
    if (reduced.pivots.len()..equations.len()).any(|row| !reduced.matrix[(row, columns)].is_zero())
    {
        return Ok(LinearOutcome::Inconsistent);
    }
    let free = (0..variables.len())
        .filter(|column| reduced.pivots.binary_search(column).is_err())
        .collect::<Vec<_>>();
    let mut values: Vec<Option<Expr>> = vec![None; variables.len()];
    for (row, column) in reduced.pivots.iter().enumerate() {
        crate::check_cancelled()?;
        let mut terms = vec![
            reduced.matrix[(row, columns)]
                .to_expr()
                .map_err(SolveError::invalid)?,
        ];
        for &free_column in &free {
            let coefficient = &reduced.matrix[(row, free_column)];
            if coefficient.is_zero() {
                continue;
            }
            let coefficient = coefficient.neg().to_expr().map_err(SolveError::invalid)?;
            terms.push(Expr::mul([
                coefficient,
                Expr::symbol(ordered[free_column].name()),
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

fn univariate_solution(
    expression: &Expr,
    polynomial: &Polynomial,
    variable: &Symbol,
    domain: SolveDomain,
) -> SolveResult<Option<Vec<Row>>> {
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
    // Radical formulas stop at quartics. Do not materialize a dense vector for a
    // sparse polynomial of higher degree before its native solver checks the limits.
    if degree > 4 {
        if !rational {
            return Ok(None);
        }
        let rows = match domain {
            SolveDomain::Generic => algebraic_root_rows(polynomial, variable)?,
            SolveDomain::Reals => real_rows(
                real_roots(polynomial).map_err(SolveError::invalid)?,
                variable,
            ),
        };
        return Ok(Some(rows));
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
                            return Err(SolveError::invalid(
                                "domain=Reals cannot certify symbolic radical roots",
                            ));
                        }
                    }
                }
                return Ok(Some(expression_rows(real, variable)));
            }
            let isolated = real_roots(polynomial).map_err(SolveError::invalid)?;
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

fn algebraic_root_rows(polynomial: &Polynomial, variable: &Symbol) -> SolveResult<Vec<Row>> {
    Ok(algebraic_roots(polynomial, variable)
        .map_err(SolveError::invalid)?
        .into_iter()
        .map(|root| vec![(variable.clone(), SolutionValue::Algebraic(root))])
        .collect())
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

fn embedded_system(
    expressions: &[Expr],
    variables: &[Symbol],
    field: &AlgebraicCoefficients,
) -> SolveResult<Vec<Row>> {
    let mut system_variables = variables.to_vec();
    let mut generators = expressions
        .iter()
        .map(|e| field.polynomial(e).map_err(SolveError::invalid))
        .collect::<SolveResult<Vec<_>>>()?;
    field.adjoin(&mut system_variables, &mut generators);
    let rows = solve_algebraic_system_with(&generators, &system_variables, Presentation::Indexed)
        .map_err(SolveError::invalid)?;
    let mut result = Vec::new();
    for mut row in rows {
        crate::check_cancelled()?;
        let coordinate = row.pop().expect("adjoined generator coordinate");
        if field
            .matches_generator(&coordinate)
            .map_err(SolveError::invalid)?
        {
            result.push(
                variables
                    .iter()
                    .cloned()
                    .zip(row.into_iter().map(SolutionValue::Algebraic))
                    .collect(),
            );
        }
    }
    Ok(result)
}

fn algebraic_system_solution(
    generators: &[Polynomial],
    variables: &[Symbol],
) -> SolveResult<Vec<Row>> {
    let solutions = solve_algebraic_system(generators, variables).map_err(SolveError::invalid)?;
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

fn real_system_solution(generators: &[Polynomial], variables: &[Symbol]) -> SolveResult<Vec<Row>> {
    let rows = super::roots::solve_real_system(
        generators,
        variables,
        super::roots::RealSystemMethod::Auto,
    )?;
    Ok(real_system_rows(rows, variables))
}

fn real_system_rows(rows: Vec<Vec<RealAlgebraic>>, variables: &[Symbol]) -> Vec<Row> {
    rows.into_iter()
        .map(|row| {
            variables
                .iter()
                .zip(row)
                .map(|(variable, root)| {
                    let value = rational_expression(&root)
                        .map_or(SolutionValue::Real(root), SolutionValue::Expression);
                    (variable.clone(), value)
                })
                .collect()
        })
        .collect()
}

fn rational_expression(root: &RealAlgebraic) -> Option<Expr> {
    if root.is_zero() {
        return Some(Expr::integer(0));
    }
    root.exact_rational().map(Expr::from_normalized_rational)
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

/// Solves `equations` as zero-valued expressions over the generic domain.
#[cfg(test)]
fn solve(expressions: &[Expr], declared: &[Symbol]) -> SolveResult<Vec<Vec<(Symbol, Expr)>>> {
    let rows = solve_with_domain(expressions, declared, SolveDomain::Generic)?;
    rows.into_iter()
        .map(|row| {
            row.into_iter()
                .map(|(variable, value)| match value {
                    SolutionValue::Expression(expression) => Ok((variable, expression)),
                    SolutionValue::Algebraic(root) => Ok((variable, root.to_expr())),
                    SolutionValue::Real(_) => Err(SolveError::invalid(
                        "internal error: generic solve produced a real-algebraic value",
                    )),
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ParseOptions, parse_expr_with};

    #[test]
    fn solve_filters_by_declarations_on_the_variable_not_just_the_equation() {
        use crate::math::{SymbolAssumptionKind, declarations::declared_symbol};
        let positive = declared_symbol("x", [(SymbolAssumptionKind::Positive, true)]).unwrap();
        let equation = Expr::pow(Expr::symbol("x"), 2).unwrap() - Expr::integer(1);
        let rows = solve_equations(&[equation], &[positive], SolveDomain::Reals).unwrap();
        assert_eq!(rows.len(), 1);
        assert!(
            matches!(&rows[0][..], [(variable, SolutionValue::Expression(value))]
            if variable.name() == "x" && value.without_conditions() == Expr::integer(1))
        );
    }

    #[test]
    fn cancelled_solve_does_not_retry_as_a_transcendental_equation() {
        let token = crate::CancellationToken::new();
        token.cancel();
        let result = crate::with_cancellation(&token, || {
            solve_candidates(
                &[Expr::symbol("x")],
                &[Symbol::new("x")],
                SolveDomain::Reals,
            )
        });
        let Err(error) = result else {
            panic!("expected a cancellation error")
        };
        assert!(error.to_string().contains("computation cancelled"));
    }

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
    fn linear_solution_skips_free_columns_but_never_pivots_on_the_rhs() {
        let variables = [Symbol::new("x"), Symbol::new("y")];
        let y = Expr::symbol("y");
        let equations = [y.clone(), Expr::add([y, Expr::integer(-1)])];
        let LinearOutcome::Solutions(rows) = linear_solution(&equations[..1], &variables).unwrap()
        else {
            panic!("expected one free variable");
        };
        assert_eq!(rows, vec![vec![(variables[1].clone(), Expr::integer(0))]]);
        assert!(matches!(
            linear_solution(&equations, &variables).unwrap(),
            LinearOutcome::Inconsistent
        ));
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
        let derivative = crate::differentiate(&expression, &w).unwrap();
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
        let quotient = parse_expr_with("(x^2 - 1)/(x - 1)", ParseOptions::mathematica()).unwrap();
        assert_eq!(
            solve(&[quotient], std::slice::from_ref(&x)).unwrap(),
            vec![vec![(x.clone(), Expr::integer(-1))]],
        );

        let already_cancelled = parse_expr_with("(x/x)*x", ParseOptions::mathematica()).unwrap();
        assert!(solve(&[already_cancelled], &[x]).unwrap().is_empty());
    }

    #[test]
    fn solve_rational_equation_keeps_guards_out_of_opaque_parameter_values() {
        let x = Symbol::new("x");
        let parameter = Expr::apply("f", [Expr::symbol("a")]);
        let equation = parse_expr_with("(x/x)*f[a] + x", ParseOptions::mathematica()).unwrap();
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
            parse_expr_with("(x^2 - 1)/(x + 2)", ParseOptions::mathematica()).unwrap(),
            parse_expr_with("(y - x)/(y - 1)", ParseOptions::mathematica()).unwrap(),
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
        let identity = parse_expr_with("x/x - 1", ParseOptions::mathematica()).unwrap();
        let expected = argument.with_domain_condition(DomainCondition::NonZero(argument.clone()));
        assert_eq!(
            solve(&[identity], std::slice::from_ref(&x)).unwrap(),
            vec![vec![(x, expected)]]
        );
    }

    #[test]
    fn algebraic_rational_points_distinguish_irrational_from_inconsistent() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let vars = ["x", "y"].map(Symbol::new);
        let a = Expr::apply("sqrt", [Expr::integer(2)]);
        let result =
            solve_polynomial_equations(&[x.clone() - a.clone(), y.clone()], &vars).unwrap();
        assert!(!result.is_unit_ideal());
        assert!(result.solutions().is_empty());
        let result =
            solve_polynomial_equations(&[a * (x.clone() - Expr::integer(1)), y - x], &vars)
                .unwrap();
        assert_eq!(
            result.solutions(),
            &[vec![BigRational::from_integer(1.into()); 2]]
        );
    }

    #[test]
    fn algebraic_dispatch_keeps_the_embedded_root_in_both_domains() {
        let vars = ["x", "y"].map(Expr::symbol);
        let [x, y] = vars.clone();
        let a = Expr::apply("sqrt", [Expr::integer(2)]);
        let equations = [x.clone() - a, y.clone() - Expr::pow(x.clone(), 2).unwrap()];
        for domain in [SolveDomain::Reals, SolveDomain::Generic] {
            let rows = solve_equations(&equations, &vars, domain).unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].len(), 2);
        }
        let i = Expr::exact_constant(crate::ExactConstant::ImaginaryUnit);
        let equations = [x.clone() - i, y - Expr::pow(x, 2).unwrap()];
        let rows = solve_equations(&equations, &vars, SolveDomain::Generic).unwrap();
        assert_eq!(rows.len(), 1);
        let SolutionValue::Expression(value) = &rows[0][1].1 else {
            panic!("expected the rendered coordinate")
        };
        assert_eq!(*value, Expr::integer(-1));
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
        let equations = [parse_expr_with("(x^5 - 2)/x", ParseOptions::mathematica()).unwrap()];
        let rows = solve_with_domain(&equations, &[x], SolveDomain::Reals).unwrap();
        assert!(
            matches!(rows.as_slice(), [row] if matches!(row.as_slice(), [(_, SolutionValue::Real(root))] if !root.is_zero()))
        );
    }
}
