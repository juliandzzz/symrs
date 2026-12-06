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
    } else if let Some(result) = inverses::solve_trigonometric_combination(&terms, var, &parameter)
    {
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

fn general_power(value: &Expr) -> Option<(&Expr, &Expr)> {
    let ExprView::Function {
        function,
        args: [base, exponent],
    } = value.view()
    else {
        return None;
    };
    matches!(function.name(), "Power" | "pow" | "real_power").then_some((base, exponent))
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

    fn exponential_exponent(
        &self,
        var: &Symbol,
    ) -> Option<Result<Polynomial, TranscendentalSolveError>> {
        let [factor] = self.factors.as_slice() else {
            return None;
        };
        if let Some((Head::Exp, argument)) = Head::application(factor) {
            return Some(Ok(Polynomial::in_variable(argument, var)?));
        }
        let (base, exponent) = general_power(factor)?;
        if depends_on(base, var) {
            return None;
        }
        let polynomial = Polynomial::in_variable(exponent, var)?;
        Some(match sign(base) {
            Some(Ordering::Greater) => Ok(polynomial.scaled(exact::log(base.clone()))),
            Some(_) => Err(TranscendentalSolveError::UnsupportedEquation),
            None => Err(TranscendentalSolveError::UndeterminedDomain),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use num_traits::ToPrimitive;
    use symrs_core::{DomainCondition, ExactConstant, Expr, ExprView, Symbol};

    use crate::math::{eval_product_log_f64, real_power};

    use super::{
        SetDomain, SymbolicSet, TranscendentalSolveError, solve_transcendental,
        solve_transcendental_with_assumptions,
    };

    #[test]
    fn lambert_real_branches_and_branch_point() {
        let x = Expr::symbol("x");
        let exponential_product = Expr::mul([x.clone(), call("exp", x.clone())]);
        let two = equation(exponential_product.clone(), rational(-1, 4));
        assert_roots(&two, 2, |x| x * x.exp() + 0.25);
        let impossible = equation(exponential_product.clone(), rational(-2, 5));
        assert_eq!(solve(&impossible), SymbolicSet::Empty);
        let branch_point = Expr::mul([Expr::integer(-1), call("exp", Expr::integer(-1))]);
        assert_eq!(
            solve(&equation(exponential_product, branch_point)),
            SymbolicSet::finite([Expr::integer(-1)])
        );

        let mixed = equation(
            Expr::add([
                call("exp", x.clone()),
                Expr::mul([Expr::integer(-3), x.clone()]),
            ]),
            Expr::integer(0),
        );
        assert_roots(&mixed, 2, |x| x.exp() - 3.0 * x);
        let shifted = equation(
            Expr::add([
                call("ln", Expr::add([x.clone(), Expr::integer(2)])),
                Expr::mul([Expr::integer(-1), x.clone()]),
            ]),
            Expr::integer(2),
        );
        assert_roots(&shifted, 0, |_| unreachable!());
        let shifted = equation(
            Expr::add([
                call("ln", Expr::add([x.clone(), Expr::integer(2)])),
                Expr::mul([Expr::integer(-1), x.clone()]),
            ]),
            Expr::integer(0),
        );
        assert_roots(&shifted, 2, |x| (x + 2.0).ln() - x);
        let logarithm_product = equation(
            Expr::mul([x.clone(), call("log", x.clone())]),
            rational(-1, 4),
        );
        assert_roots(&logarithm_product, 2, |x| x * x.ln() + 0.25);
        let power = Expr::apply("Power", [x.clone(), x]);
        assert_roots(&equation(power.clone(), rational(3, 4)), 2, |x| {
            x.powf(x) - 0.75
        });
        assert_eq!(solve(&equation(power, rational(1, 2))), SymbolicSet::Empty);
    }

    #[test]
    fn quadratic_exponential_keeps_both_signs_and_real_lambert_branches() {
        let x = Expr::symbol("x");
        let a = call("log", Expr::integer(2));
        let problem = equation(real_power(Expr::integer(2), x.clone()), power(x.clone(), 2));
        let exponential_product = Expr::mul([
            x.clone(),
            call("exp", Expr::mul([rational(-1, 2), a, x.clone()])),
        ]);
        let negative = solve(&equation(exponential_product.clone(), Expr::integer(-1)));
        let positive = solve(&equation(exponential_product, Expr::integer(1)));
        assert_eq!(solve(&problem), negative.union(positive));
        assert_roots(&problem, 3, |x| 2.0_f64.powf(x) - x * x);

        let no_positive = equation(
            call("exp", Expr::mul([Expr::integer(2), x.clone()])),
            power(x.clone(), 2),
        );
        assert_roots(&no_positive, 1, |x| (2.0 * x).exp() - x * x);
        let same_sign = Expr::add([call("exp", x.clone()), power(x.clone(), 2)]);
        assert_eq!(solve(&same_sign), SymbolicSet::Empty);

        let unknown_sign = equation(
            call("exp", x.clone()),
            Expr::mul([Expr::symbol("a"), power(x.clone(), 2)]),
        );
        assert_eq!(
            solve_transcendental(&unknown_sign, &Symbol::new("x")),
            Err(TranscendentalSolveError::UndeterminedDomain),
        );
        assert_eq!(
            solve(&equation(
                real_power(Expr::integer(1), x.clone()),
                power(x, 2)
            )),
            SymbolicSet::finite([Expr::integer(-1), Expr::integer(1)]),
        );
    }

    #[test]
    fn affine_square_merges_the_lambert_branch_point_and_retains_source_guards() {
        let x = Expr::symbol("x");
        let exponent = Expr::add([Expr::mul([Expr::integer(2), x.clone()]), Expr::integer(-6)]);
        let line = Expr::add([Expr::integer(2), Expr::mul([Expr::integer(-1), x.clone()])]);
        let problem = equation(call("exp", exponent), power(line, 2));
        assert_roots(&problem, 2, |x| (2.0 * x - 6.0).exp() - (2.0 - x).powi(2));
        let branch_point = Expr::integer(3);
        assert_eq!(solve(&problem).contains(&branch_point), Some(true));
        let guarded = problem
            .with_domain_condition(DomainCondition::NonZero(Expr::add([x, Expr::integer(-3)])));
        let SymbolicSet::Finite(roots) = solve(&guarded) else {
            panic!("expected one remaining root");
        };
        assert_eq!(roots.len(), 1);
    }

    #[test]
    fn exponential_and_logarithm_substitutions_keep_only_real_domain() {
        let x = Expr::symbol("x");
        let exponential = Expr::add([
            call("exp", Expr::mul([Expr::integer(2), x.clone()])),
            Expr::mul([Expr::integer(-5), call("exp", x.clone())]),
            Expr::integer(6),
        ]);
        assert_roots(&exponential, 2, |x| (2.0 * x).exp() - 5.0 * x.exp() + 6.0);
        let no_real = Expr::add([power(call("exp", x.clone()), 2), Expr::integer(2)]);
        assert_eq!(solve(&no_real), SymbolicSet::Empty);
        let no_positive = Expr::add([power(call("exp", x.clone()), 2), call("exp", x.clone())]);
        assert_eq!(solve(&no_positive), SymbolicSet::Empty);
        let logarithm = power(call("log", Expr::add([Expr::integer(2), x.clone()])), 2);
        assert_roots(&equation(logarithm, Expr::integer(4)), 2, |x| {
            (x + 2.0).ln().powi(2) - 4.0
        });
        let log_sum = Expr::add([
            call("ln", x.clone()),
            call("ln", Expr::add([x.clone(), Expr::integer(1)])),
        ]);
        assert_roots(&log_sum, 1, |x| x.ln() + (x + 1.0).ln());
        assert_roots(&equation(log_sum, Expr::integer(1)), 1, |x| {
            x.ln() + (x + 1.0).ln() - 1.0
        });
        let exponential_equality = equation(
            Expr::apply(
                "Power",
                [Expr::integer(2), Expr::add([x.clone(), Expr::integer(1)])],
            ),
            Expr::apply("Power", [Expr::integer(3), x]),
        );
        assert_roots(&exponential_equality, 1, |x| {
            2.0_f64.powf(x + 1.0) - 3.0_f64.powf(x)
        });
    }

    #[test]
    fn positive_base_powers_support_quartic_exponents() {
        let x = Expr::symbol("x");
        let exponent = Expr::mul([Expr::integer(4), power(x.clone(), 2)]);
        let equation = equation(
            Expr::apply("Power", [Expr::integer(2), power(x, 4)]),
            Expr::apply("Power", [Expr::integer(2), exponent]),
        );
        assert_roots(&equation, 3, |x| {
            2.0_f64.powf(x.powi(4)) - 2.0_f64.powf(4.0 * x.powi(2))
        });
    }

    #[test]
    fn integer_images_cover_linear_phase_and_polynomial_families() {
        let x = Expr::symbol("x");
        let line = Expr::add([Expr::mul([Expr::integer(2), x.clone()]), Expr::integer(1)]);
        let sine = equation(call("sin", line.clone()), rational(1, 2));
        assert_images(&sine, 2, |x| (2.0 * x + 1.0).sin() - 0.5);
        let cosine = equation(call("cos", line.clone()), Expr::integer(-1));
        assert_images(&cosine, 1, |x| (2.0 * x + 1.0).cos() + 1.0);
        let tangent = equation(call("tan", line), Expr::integer(2));
        assert_images(&tangent, 1, |x| (2.0 * x + 1.0).tan() - 2.0);
        let phase = equation(
            Expr::add([call("sin", x.clone()), call("cos", x.clone())]),
            Expr::integer(1),
        );
        assert_images(&phase, 2, |x| x.sin() + x.cos() - 1.0);
        let trig_polynomial = equation(power(call("sin", x.clone()), 2), rational(1, 4));
        assert_images(&trig_polynomial, 4, |x| x.sin().powi(2) - 0.25);
        assert_eq!(
            solve(&equation(call("cos", x), Expr::integer(2))),
            SymbolicSet::Empty
        );
    }

    #[test]
    fn double_angle_keeps_the_cosine_zero_family_and_both_sine_families() {
        let x = Expr::symbol("x");
        let double = call("sin", Expr::mul([Expr::integer(2), x.clone()]));
        let problem = equation(double.clone(), call("cos", x.clone()));
        let cosine_zero = solve(&call("cos", x.clone()));
        let sine_half = solve(&equation(call("sin", x.clone()), rational(1, 2)));
        assert_eq!(solve(&problem), cosine_zero.union(sine_half));
        assert_images(&problem, 3, |x| (2.0 * x).sin() - x.cos());

        let symbolic = equation(
            double.clone(),
            Expr::mul([Expr::symbol("a"), call("cos", x.clone())]),
        );
        let SymbolicSet::Union(images) = solve(&symbolic) else {
            panic!("expected one unconditional cosine image and two guarded sine images");
        };
        assert_eq!(images.len(), 3);
        let guarded_count = images
            .iter()
            .filter(|image| {
                matches!(image, SymbolicSet::ImageSet { expr, .. } if !expr.domain_conditions().is_empty())
            })
            .count();
        assert_eq!(guarded_count, 2);

        let line = Expr::add([Expr::integer(2), Expr::mul([Expr::integer(-3), x.clone()])]);
        let double_line = Expr::add([Expr::integer(4), Expr::mul([Expr::integer(-6), x.clone()])]);
        let only_cosine_zero = equation(
            call("sin", double_line),
            Expr::mul([Expr::integer(3), call("cos", line.clone())]),
        );
        assert_eq!(solve(&only_cosine_zero), solve(&call("cos", line)));

        let offset_mismatch = equation(
            double.clone(),
            call("cos", Expr::add([x.clone(), Expr::integer(1)])),
        );
        let nonzero_constant = equation(Expr::add([double, call("cos", x)]), Expr::integer(1));
        for unsupported in [offset_mismatch, nonzero_constant] {
            assert_eq!(
                solve_transcendental(&unsupported, &Symbol::new("x")),
                Err(TranscendentalSolveError::UnsupportedEquation),
            );
        }
    }

    #[test]
    fn hyperbolic_ranges_and_inversion() {
        let x = Expr::symbol("x");
        assert_roots(
            &equation(call("sinh", x.clone()), Expr::integer(-2)),
            1,
            |x| x.sinh() + 2.0,
        );
        assert_roots(
            &equation(call("cosh", x.clone()), Expr::integer(2)),
            2,
            |x| x.cosh() - 2.0,
        );
        assert_roots(&equation(call("tanh", x.clone()), rational(1, 2)), 1, |x| {
            x.tanh() - 0.5
        });
        assert_eq!(
            solve(&equation(call("cosh", x.clone()), Expr::integer(0))),
            SymbolicSet::Empty
        );
        assert_eq!(
            solve(&equation(call("tanh", x), Expr::integer(1))),
            SymbolicSet::Empty
        );
    }

    #[test]
    fn domain_guards_survive_equation_cancellation() {
        let x = Expr::symbol("x");
        let zero = Expr::integer(0);
        let positive_domain = solve(&equation(call("ln", x.clone()), call("ln", x.clone())));
        assert_eq!(positive_domain.contains(&zero), Some(false));
        assert_eq!(positive_domain.contains(&Expr::integer(1)), Some(true));
        let tangent = call("tan", x.clone());
        let tangent_domain = solve(&equation(tangent.clone(), tangent));
        assert_eq!(tangent_domain.contains(&zero), Some(true));
        let pole = Expr::mul([rational(1, 2), Expr::exact_constant(ExactConstant::Pi)]);
        assert_eq!(tangent_domain.contains(&pole), Some(false));
        let forbidden = x
            .clone()
            .with_domain_condition(DomainCondition::NonZero(x.clone()));
        assert_eq!(solve(&forbidden), SymbolicSet::Empty);
        assert_eq!(
            solve(&equation(
                Expr::add([call("ln", x.clone()), x.clone()]),
                call("ln", x)
            )),
            SymbolicSet::Empty
        );
        assert_eq!(
            solve_transcendental(&Expr::apply("unknown", [zero]), &Symbol::new("x")),
            Err(TranscendentalSolveError::UnsupportedEquation)
        );
    }

    #[test]
    fn set_operations_decide_exact_rational_and_integer_membership() {
        let x = Expr::symbol("x");
        let n = Symbol::new("n");
        let image = SymbolicSet::ImageSet {
            param: n,
            expr: Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(2), Expr::symbol("n")]),
            ]),
            domain: SetDomain::Integers,
        };
        assert_eq!(image.contains(&Expr::integer(3)), Some(true));
        assert_eq!(image.contains(&Expr::integer(2)), Some(false));
        assert_eq!(image.contains(&x), None);
        let interval = SymbolicSet::Interval {
            lower: Some(Expr::integer(1)),
            upper: Some(Expr::integer(3)),
            left_open: false,
            right_open: true,
        };
        let points = SymbolicSet::finite([Expr::integer(0), Expr::integer(2), Expr::integer(3)]);
        assert_eq!(
            interval.clone().intersection(points.clone()),
            SymbolicSet::finite([Expr::integer(2)])
        );
        assert_eq!(
            interval
                .clone()
                .union(points.clone())
                .contains(&Expr::integer(3)),
            Some(true)
        );
        assert_eq!(
            interval.complement(points).contains(&Expr::integer(2)),
            Some(false)
        );
        assert_eq!(
            solve(&call("sin", x)).contains(&Expr::exact_constant(ExactConstant::Pi)),
            Some(true)
        );
    }

    fn solve(expr: &Expr) -> SymbolicSet {
        solve_transcendental(expr, &Symbol::new("x"))
            .unwrap_or_else(|error| panic!("{expr}: {error}"))
    }

    fn assert_roots(equation: &Expr, expected_count: usize, residual: impl Fn(f64) -> f64) {
        let solution = solve(equation);
        if expected_count == 0 {
            assert_eq!(solution, SymbolicSet::Empty);
            return;
        }
        let SymbolicSet::Finite(roots) = solution else {
            panic!("expected finite set: {solution:?}");
        };
        assert_eq!(roots.len(), expected_count, "{equation}");
        for root in roots {
            let value = eval(&root, &BTreeMap::new());
            assert!(
                residual(value).abs() < 1e-10,
                "{equation}: {root} evaluated to {value}"
            );
        }
    }

    fn assert_images(equation: &Expr, expected_count: usize, residual: impl Fn(f64) -> f64) {
        let solution = solve(equation);
        let images = if let SymbolicSet::Union(images) = solution {
            images
        } else {
            vec![solution]
        };
        assert_eq!(images.len(), expected_count, "{equation}");
        for image in images {
            let SymbolicSet::ImageSet {
                param,
                expr,
                domain: SetDomain::Integers,
            } = image
            else {
                panic!("expected integer image: {image:?}");
            };
            for n in -2..=2 {
                let value = eval(&expr, &BTreeMap::from([(param.clone(), f64::from(n))]));
                assert!(
                    residual(value).abs() < 1e-10,
                    "{equation}: {expr} evaluated to {value}"
                );
            }
        }
    }

    fn call(name: &str, arg: Expr) -> Expr {
        Expr::apply(name, [arg])
    }
    fn equation(left: Expr, right: Expr) -> Expr {
        Expr::apply("Eq", [left, right])
    }
    fn power(base: Expr, exponent: u32) -> Expr {
        Expr::pow(base, exponent).unwrap()
    }
    fn rational(numerator: i32, denominator: i32) -> Expr {
        Expr::rational(numerator, denominator).unwrap()
    }

    fn eval(expr: &Expr, values: &BTreeMap<Symbol, f64>) -> f64 {
        let evaluate = |expr| eval(expr, values);
        match expr.view() {
            ExprView::Rational(r) => r.to_f64().unwrap(),
            ExprView::Symbol(s) => values[s],
            ExprView::Add(terms) => terms.iter().map(evaluate).sum(),
            ExprView::Mul(factors) => factors.iter().map(evaluate).product(),
            ExprView::Pow { base, exponent } => evaluate(base).powi(exponent.to_i32().unwrap()),
            ExprView::RationalPow { base, exponent } => {
                evaluate(base).powf(exponent.to_f64().unwrap())
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("Pi", []) => std::f64::consts::PI,
                ("exp", [x]) => evaluate(x).exp(),
                ("log", [x]) => evaluate(x).ln(),
                ("ArcSin", [x]) => evaluate(x).asin(),
                ("ArcCos", [x]) => evaluate(x).acos(),
                ("ArcTan", [x]) => evaluate(x).atan(),
                ("atan2", [y, x]) => evaluate(y).atan2(evaluate(x)),
                ("ArcSinh", [x]) => evaluate(x).asinh(),
                ("ArcCosh", [x]) => evaluate(x).acosh(),
                ("principal_power", [base, exponent]) => evaluate(base).powf(evaluate(exponent)),
                ("ProductLog", [x]) => eval_product_log_f64(evaluate(x)).unwrap(),
                ("ProductLog", [_branch, x]) => {
                    let target = evaluate(x);
                    let (mut lo, mut hi) = (-1024.0_f64, -1.0_f64);
                    for _ in 0..96 {
                        let mid = f64::midpoint(lo, hi);
                        if mid * mid.exp() > target {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    f64::midpoint(lo, hi)
                }
                _ => panic!("unrecognized result: {expr}"),
            },
        }
    }

    #[test]
    fn solves_parametric_and_concrete_radical_equations_with_domain_filtering() {
        let x = Expr::symbol("x");
        let d = Expr::symbol("D");
        let lam = Expr::symbol("lam");
        let alpha = Expr::symbol("alpha");
        let s = Expr::symbol("s");
        let x_sym = Symbol::new("x");

        // Parametric: (lam/alpha) * x / sqrt(1 - x^2 / D^2) = s
        let inner = Expr::add([
            Expr::integer(1),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(x.clone(), 2).unwrap(),
                Expr::pow(d.clone(), -2).unwrap(),
            ]),
        ]);
        let lhs = Expr::mul([
            lam.clone(),
            Expr::pow(alpha.clone(), -1).unwrap(),
            x.clone(),
            Expr::pow_rational(inner, num_rational::BigRational::new((-1).into(), 2.into()))
                .unwrap(),
        ]);
        let eq = Expr::apply("Eq", [lhs, s.clone()]);
        let SymbolicSet::Finite(roots) = solve_transcendental(&eq, &x_sym).unwrap() else {
            panic!("expected finite parametric roots");
        };
        assert_eq!(roots.len(), 2);

        // With positive parameter assumptions, only the positive root survives.
        let mut positive_params = crate::math::Assumptions::new();
        for sym in [&d, &lam, &alpha, &s] {
            positive_params
                .assume(crate::math::Predicate::positive(sym.clone()), true)
                .unwrap();
        }
        let SymbolicSet::Finite(pos_roots) =
            solve_transcendental_with_assumptions(&eq, &x_sym, &positive_params).unwrap()
        else {
            panic!("expected single positive root under positive assumptions");
        };
        assert_eq!(pos_roots.len(), 1, "pos_roots = {pos_roots:?}");

        // Concrete radical equations: valid vs extraneous roots.
        let sqrt_x_plus_1 = Expr::pow_rational(
            Expr::add([x.clone(), Expr::integer(1)]),
            num_rational::BigRational::new(1.into(), 2.into()),
        )
        .unwrap();
        assert_eq!(
            solve_transcendental(
                &Expr::add([sqrt_x_plus_1.clone(), Expr::integer(-2)]),
                &x_sym
            )
            .unwrap(),
            SymbolicSet::finite([Expr::integer(3)]),
        );
        assert_eq!(
            solve_transcendental(&Expr::add([sqrt_x_plus_1, Expr::integer(1)]), &x_sym).unwrap(),
            SymbolicSet::Empty,
        );

        // Two square roots: sqrt(x) + sqrt(x + 3) = 3 -> x = 1; = 1 -> empty.
        let half = num_rational::BigRational::new(1.into(), 2.into());
        let sum_roots = Expr::add([
            Expr::pow_rational(x.clone(), half.clone()).unwrap(),
            Expr::pow_rational(Expr::add([x, Expr::integer(3)]), half).unwrap(),
        ]);
        assert_eq!(
            solve_transcendental(&Expr::add([sum_roots.clone(), Expr::integer(-3)]), &x_sym)
                .unwrap(),
            SymbolicSet::finite([Expr::integer(1)]),
        );
        assert_eq!(
            solve_transcendental(&Expr::add([sum_roots, Expr::integer(-1)]), &x_sym).unwrap(),
            SymbolicSet::Empty,
        );
    }

    #[test]
    fn solves_nested_reciprocal_sqrt_form_directly() {
        let x = Expr::symbol("x");
        let d = Expr::symbol("D");
        let lam = Expr::symbol("lam");
        let alpha = Expr::symbol("alpha");
        let s = Expr::symbol("s");
        let inner = Expr::add([
            Expr::integer(1),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(x.clone(), 2).unwrap(),
                Expr::pow(Expr::pow(d, 2).unwrap(), -1).unwrap(),
            ]),
        ]);
        let sqrt_inner =
            Expr::pow_rational(inner, num_rational::BigRational::new(1.into(), 2.into())).unwrap();
        let lhs = Expr::mul([
            lam,
            Expr::pow(alpha, -1).unwrap(),
            x,
            Expr::pow(sqrt_inner, -1).unwrap(),
        ]);
        let residual = Expr::add([lhs, Expr::mul([Expr::integer(-1), s])]);
        let res = solve_transcendental(&residual, &Symbol::new("x"));
        assert!(res.is_ok(), "failed on nested reciprocal sqrt: {res:?}");
    }
}
