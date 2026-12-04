//! Exact univariate transcendental solving on real branches.

#![allow(clippy::mutable_key_type)] // Expr keys are immutable; the interior hash cache is derived.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};

use num_traits::Zero;
use symrs_core::{DomainCondition, Expr, ExprError, ExprView, Symbol, free_symbols, substitute};
use thiserror::Error;

use crate::math::{Assumptions, REAL_POSITIVE_DOMAIN_PREDICATE, radical_roots};

mod exact;
mod inverses;
mod lambert;
mod polynomial;
mod radical;
mod sets;

pub use sets::{SetDomain, SymbolicSet};

use exact::{condition_truth, exp, is_zero, negate, sign, subtract};
use polynomial::{Affine, Polynomial};

/// The solver distinguishes proved emptiness from expressions it cannot solve.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum TranscendentalSolveError {
    #[error("unsupported real transcendental equation form")]
    UnsupportedEquation,
    #[error("a domain or degree condition requires an unresolved case split")]
    UndeterminedDomain,
    #[error("the substitution polynomial could not be solved by radicals")]
    UnsupportedPolynomial,
    #[error("the equation exceeds the transcendental solver input limit")]
    ResourceLimit,
}

/// Solves an expression equal to zero, or a binary `Eq`/`Equal` application.
///
/// The unknown and other scalar symbols are real. Variable-exponent `Power`,
/// `pow`, and `real_power` use the positive-base real branch. Unresolved root
/// domain predicates remain on individual elements or images; parameter
/// degeneracies that need a separate case split are rejected.
///
/// # Errors
/// Returns an error for unsupported forms, unresolved case splits or exceeded
/// resource bounds. Polynomial substitutions are limited to degree four.
pub fn solve_transcendental(
    equation: &Expr,
    var: &Symbol,
) -> Result<SymbolicSet, TranscendentalSolveError> {
    solve_transcendental_with_assumptions(equation, var, &Assumptions::new())
}

/// Solves an expression equal to zero, or a binary `Eq`/`Equal` application,
/// using caller-supplied real sign assumptions to prune extraneous branches.
pub fn solve_transcendental_with_assumptions(
    equation: &Expr,
    var: &Symbol,
    assumptions: &Assumptions,
) -> Result<SymbolicSet, TranscendentalSolveError> {
    let (residual, source_domains) = match equation.view() {
        ExprView::Function {
            function,
            args: [left, right],
        } if matches!(function.name(), "Eq" | "Equal") => {
            let mut fuel = 4096;
            let mut source_domains = checked_domains(left, &mut fuel)?;
            source_domains.extend(checked_domains(right, &mut fuel)?);
            (subtract(left.clone(), right.clone()), source_domains)
        }
        _ => (equation.clone(), checked_domains(equation, &mut 4096)?),
    };
    let residual_domains = checked_domains(&residual, &mut 4096)?;
    let conditions = equation
        .domain_conditions()
        .iter()
        .cloned()
        .chain(source_domains.into_iter().filter(|condition| {
            !condition_depends_on(condition, var) || !residual_domains.contains(condition)
        }))
        .collect::<BTreeSet<_>>();
    if conditions
        .iter()
        .any(|condition| condition_truth(condition) == Some(false))
    {
        return Ok(SymbolicSet::Empty);
    }
    let parameter = fresh_parameter(equation, var);
    let terms = Terms::split(&residual, var);
    let result = if terms.dependent.is_empty() {
        constant_solution(&terms.constant)?
    } else if let Some(result) = lambert::solve(&terms, var) {
        result?
    } else if let Some(result) = solve_log_sum(&terms, var) {
        result?
    } else if let Some(result) = inverses::solve_phase(&terms, var, &parameter) {
        result?
    } else if let Some(result) = inverses::solve_exponential_equality(&terms, var) {
        result?
    } else if let Some(result) = inverses::solve_atom_polynomial(&residual, var, &parameter) {
        result?
    } else if let Some(result) = radical::solve(&residual, var, assumptions) {
        result?
    } else if let Some(affine) = Affine::parse(&residual, var) {
        solve_affine(&affine)?
    } else {
        return Err(TranscendentalSolveError::UnsupportedEquation);
    };
    restrict(result, var, &conditions)
}

fn solve_log_sum(terms: &Terms<'_>, var: &Symbol) -> Option<SolveResult> {
    let [first, second] = terms.dependent.as_slice() else {
        return None;
    };
    if first.coefficient != second.coefficient {
        return None;
    }
    let left = first.unary(Head::Log)?;
    let right = second.unary(Head::Log)?;
    let left_poly = Polynomial::in_variable(left, var)?;
    let right_poly = Polynomial::in_variable(right, var)?;
    let result = (|| {
        require_nonzero(&first.coefficient)?;
        let value = exp(exact::divide(
            negate(terms.constant.clone()),
            &first.coefficient,
        ));
        let polynomial = left_poly
            .multiply(&right_poly)
            .ok_or(TranscendentalSolveError::UnsupportedPolynomial)?
            .subtract_constant(value);
        let conditions = [left, right]
            .into_iter()
            .map(|operand| {
                DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [operand.clone()])
            })
            .collect();
        match polynomial.coefficients() {
            [] => restrict(REALS, var, &conditions),
            [constant] => restrict(constant_solution(constant)?, var, &conditions),
            _ => restrict(
                SymbolicSet::finite(real_radicals(&polynomial)?),
                var,
                &conditions,
            ),
        }
    })();
    Some(result)
}

fn solve_affine(line: &Affine) -> SolveResult {
    match sign(&line.slope) {
        Some(Ordering::Equal) => constant_solution(&line.offset),
        Some(_) => Ok(SymbolicSet::finite([line.preimage(Expr::integer(0))])),
        None => Err(TranscendentalSolveError::UndeterminedDomain),
    }
}

fn constant_solution(value: &Expr) -> SolveResult {
    match sign(value) {
        Some(Ordering::Equal) => Ok(REALS),
        Some(_) => Ok(SymbolicSet::Empty),
        None => Err(TranscendentalSolveError::UndeterminedDomain),
    }
}

fn real_radicals(polynomial: &Polynomial) -> Result<Vec<Expr>, TranscendentalSolveError> {
    let coefficients = polynomial.coefficients();
    assert!(
        coefficients.len() > 1,
        "radicals require nonconstant polynomial"
    );
    require_nonzero(coefficients.last().expect("nonconstant polynomial"))?;
    let roots =
        radical_roots(coefficients).ok_or(TranscendentalSolveError::UnsupportedPolynomial)?;
    Ok(roots
        .into_iter()
        .filter_map(|(root, _)| match exact::reality(&root) {
            Some(false) => None,
            Some(true) => Some(root),
            None => with_guards(
                root.clone(),
                [DomainCondition::predicate(REAL_VALUE_PREDICATE, [root])],
            ),
        })
        .collect())
}

fn restrict(set: SymbolicSet, var: &Symbol, conditions: &BTreeSet<DomainCondition>) -> SolveResult {
    if conditions
        .iter()
        .all(|condition| condition_truth(condition) == Some(true))
    {
        return Ok(set);
    }
    let guard = |value: &Expr| {
        let holder = Expr::integer(0).with_conditions(conditions.iter().cloned());
        let substituted = substitute_value(&holder, var, value).ok()?;
        with_guards(
            value.clone(),
            substituted.domain_conditions().iter().cloned(),
        )
    };
    match set {
        SymbolicSet::Empty => Ok(SymbolicSet::Empty),
        SymbolicSet::Finite(values) => Ok(SymbolicSet::finite(values.iter().filter_map(guard))),
        SymbolicSet::ImageSet {
            param: parameter,
            expr: expression,
            domain,
        } => {
            Ok(
                guard(&expression).map_or(SymbolicSet::Empty, |expression| SymbolicSet::ImageSet {
                    param: parameter,
                    expr: expression,
                    domain,
                }),
            )
        }
        SymbolicSet::Union(sets) => sets
            .into_iter()
            .try_fold(SymbolicSet::Empty, |union, part| {
                Ok(union.union(restrict(part, var, conditions)?))
            }),
        set => conditions.iter().try_fold(set, |set, condition| {
            match condition_truth(condition) {
                Some(true) => return Ok(set),
                Some(false) => return Ok(SymbolicSet::Empty),
                None => {}
            }
            Ok(set.intersection(domain_of_condition(condition, var)?))
        }),
    }
}

fn domain_of_condition(condition: &DomainCondition, var: &Symbol) -> SolveResult {
    let (operand, positive) = match condition {
        DomainCondition::NonZero(operand) => (operand, false),
        DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
            (REAL_POSITIVE_DOMAIN_PREDICATE | "real.positive", [operand]) => (operand, true),
            _ => return Err(TranscendentalSolveError::UndeterminedDomain),
        },
    };
    if !positive && let Some((Head::Cos, argument)) = Head::application(operand) {
        let line =
            Affine::parse(argument, var).ok_or(TranscendentalSolveError::UndeterminedDomain)?;
        require_nonzero(&line.slope)?;
        return Ok(inverses::tangent_domain(
            &line,
            &fresh_parameter(operand, var),
        ));
    }
    let affine = Affine::parse(operand, var).ok_or(TranscendentalSolveError::UndeterminedDomain)?;
    let positive_slope = match sign(&affine.slope) {
        Some(Ordering::Greater) => true,
        Some(Ordering::Less) => false,
        _ => return Err(TranscendentalSolveError::UndeterminedDomain),
    };
    let bound = affine.preimage(Expr::integer(0));
    if !positive {
        return Ok(REALS.complement(SymbolicSet::finite([bound])));
    }
    let (lower, upper) = if positive_slope {
        (Some(bound), None)
    } else {
        (None, Some(bound))
    };
    Ok(SymbolicSet::Interval {
        lower,
        upper,
        left_open: true,
        right_open: true,
    })
}

fn with_guards(value: Expr, conditions: impl IntoIterator<Item = DomainCondition>) -> Option<Expr> {
    if value
        .domain_conditions()
        .iter()
        .any(|condition| condition_truth(condition) == Some(false))
    {
        return None;
    }
    let mut unknown = Vec::new();
    for condition in conditions {
        match condition_truth(&condition) {
            Some(false) => return None,
            Some(true) => {}
            None => unknown.push(condition),
        }
    }
    Some(value.with_conditions(unknown))
}

fn substitute_value(value: &Expr, var: &Symbol, replacement: &Expr) -> Result<Expr, ExprError> {
    substitute(
        value,
        &HashMap::from([(Expr::symbol(var.name()), replacement.clone())]),
    )
}

fn checked_domains(
    input: &Expr,
    fuel: &mut usize,
) -> Result<BTreeSet<DomainCondition>, TranscendentalSolveError> {
    check_expression_budget(input, fuel)?;
    let mut stack = vec![input];
    let mut conditions = BTreeSet::new();
    while let Some(node) = stack.pop() {
        match node.view() {
            ExprView::Function { function, args } => match (function.name(), args) {
                ("E" | "Pi", []) => {}
                (_, [argument]) => match Head::from_name(function.name()) {
                    Some(Head::Log) => {
                        conditions.insert(DomainCondition::predicate(
                            REAL_POSITIVE_DOMAIN_PREDICATE,
                            [argument.clone()],
                        ));
                    }
                    Some(Head::Tan) => {
                        conditions.insert(DomainCondition::NonZero(Expr::apply(
                            "cos",
                            [argument.clone()],
                        )));
                    }
                    Some(_) => {}
                    None => return Err(TranscendentalSolveError::UnsupportedEquation),
                },
                ("Power" | "pow" | "real_power", [base, _]) => {
                    conditions.insert(DomainCondition::predicate(
                        REAL_POSITIVE_DOMAIN_PREDICATE,
                        [base.clone()],
                    ));
                }
                _ => return Err(TranscendentalSolveError::UnsupportedEquation),
            },
            ExprView::RationalPow { base, exponent } if (exponent.denom() % 2_i32).is_zero() => {
                conditions.insert(DomainCondition::predicate(
                    "real.nonnegative",
                    [base.clone()],
                ));
            }
            _ => {}
        }
        stack.extend(node.children());
    }
    Ok(conditions)
}

fn check_expression_budget(input: &Expr, fuel: &mut usize) -> Result<(), TranscendentalSolveError> {
    let mut stack = vec![(input, 0, true)];
    while let Some((node, depth, visit_conditions)) = stack.pop() {
        *fuel = fuel
            .checked_sub(1)
            .ok_or(TranscendentalSolveError::ResourceLimit)?;
        let oversized = match node.view() {
            ExprView::Rational(r) => r.numer().bits() > 4096 || r.denom().bits() > 4096,
            ExprView::Pow { exponent, .. } => exponent.magnitude() > &256_u32.into(),
            ExprView::RationalPow { exponent, .. } => {
                exponent.numer().magnitude() > &256_u32.into()
                    || exponent.denom().magnitude() > &256_u32.into()
            }
            _ => false,
        };
        if depth > 64 || oversized {
            return Err(TranscendentalSolveError::ResourceLimit);
        }
        stack.extend(
            node.children()
                .iter()
                .map(|child| (child, depth + 1, false)),
        );
        if visit_conditions {
            // Root metadata already includes the conditions inherited from all value children.
            stack.extend(
                node.domain_conditions()
                    .iter()
                    .flat_map(condition_operands)
                    .map(|operand| (operand, depth + 1, true)),
            );
        }
    }
    Ok(())
}

fn fresh_parameter(input: &Expr, var: &Symbol) -> Symbol {
    let used = free_symbols(input);
    (0..)
        .map(|i| Symbol::new(format!("_n{i}")))
        .find(|candidate| candidate != var && !used.contains(candidate))
        .expect("a finite expression cannot exhaust the parameter namespace")
}

fn condition_operands(condition: &DomainCondition) -> &[Expr] {
    match condition {
        DomainCondition::NonZero(operand) => std::slice::from_ref(operand),
        DomainCondition::Predicate { args, .. } => args,
    }
}

fn condition_depends_on(condition: &DomainCondition, var: &Symbol) -> bool {
    condition_operands(condition)
        .iter()
        .any(|operand| operand.contains_symbol(var))
}

fn depends_on(value: &Expr, var: &Symbol) -> bool {
    value.as_symbol() == Some(var) || value.children().iter().any(|child| depends_on(child, var))
}

fn require_nonzero(value: &Expr) -> Result<(), TranscendentalSolveError> {
    match sign(value) {
        Some(Ordering::Less | Ordering::Greater) => Ok(()),
        _ => Err(TranscendentalSolveError::UndeterminedDomain),
    }
}

type SolveResult = Result<SymbolicSet, TranscendentalSolveError>;
const REALS: SymbolicSet = SymbolicSet::Domain(SetDomain::Reals);

/// Domain predicate on a radical expression whose reality is unresolved.
pub const REAL_VALUE_PREDICATE: &str = "symrs::math::real_value";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Head {
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Sinh,
    Cosh,
    Tanh,
}

impl Head {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "exp" | "Exp" => Self::Exp,
            "log" | "Log" | "ln" | "Ln" => Self::Log,
            "sin" | "Sin" => Self::Sin,
            "cos" | "Cos" => Self::Cos,
            "tan" | "Tan" => Self::Tan,
            "sinh" | "Sinh" => Self::Sinh,
            "cosh" | "Cosh" => Self::Cosh,
            "tanh" | "Tanh" => Self::Tanh,
            _ => return None,
        })
    }

    fn application(value: &Expr) -> Option<(Self, &Expr)> {
        let ExprView::Function {
            function,
            args: [arg],
        } = value.view()
        else {
            return None;
        };
        Some((Self::from_name(function.name())?, arg))
    }
}

struct Terms<'a> {
    constant: Expr,
    dependent: Vec<Term<'a>>,
}

struct Term<'a> {
    coefficient: Expr,
    factors: Vec<&'a Expr>,
}

impl<'a> Terms<'a> {
    fn split(residual: &'a Expr, variable: &Symbol) -> Self {
        let terms = match residual.view() {
            ExprView::Add(terms) => terms,
            _ => std::slice::from_ref(residual),
        };
        let mut constants = Vec::new();
        let mut dependent = Vec::new();
        for term in terms {
            let factors = match term.view() {
                ExprView::Mul(factors) => factors,
                _ => std::slice::from_ref(term),
            };
            let (factors, coefficients): (Vec<_>, Vec<_>) =
                factors.iter().partition(|node| depends_on(node, variable));
            let coefficient = Expr::mul(coefficients.into_iter().cloned());
            if factors.is_empty() {
                constants.push(coefficient);
            } else {
                dependent.push(Term {
                    coefficient,
                    factors,
                });
            }
        }
        Self {
            constant: Expr::add(constants),
            dependent,
        }
    }
}

impl<'a> Term<'a> {
    fn unary(&self, head: Head) -> Option<&'a Expr> {
        let [factor] = self.factors.as_slice() else {
            return None;
        };
        let (actual, argument) = Head::application(factor)?;
        (head == actual).then_some(argument)
    }
}

#[cfg(test)]
mod tests;
