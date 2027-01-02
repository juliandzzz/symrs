//! Exact univariate rational and semialgebraic solution sets.

use crate::RealAlgebraic;
use crate::math::{
    PolynomialConstraint, PolynomialRelation, RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE, RationalInequalityError, RationalInequalityLimits,
    RationalInequalitySolution, RealAlgebraicError, solve_rational_inequalities,
};
use crate::{
    DomainCondition, Expr, ExprView, Polynomial, RationalFunction, Symbol,
    real_geometry::{CadLimits, GeometryError, formula::RelationOp},
};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};
use std::{cmp::Ordering, collections::HashSet};

use super::{SolveError, SolveResult, semialgebraic};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum InputMode {
    Rational,
    RealSet,
}

/// Solve a univariate relation to zero while retaining source-domain exclusions.
pub fn solve_comparison(
    expr: &Expr,
    var: &Symbol,
    formula_relation: RelationOp,
    mode: InputMode,
) -> SolveResult<RationalInequalitySolution> {
    let budget = ComparisonInputBudget {
        variable: var,
        limits: RationalInequalityLimits::default(),
        nodes: 0,
        mode,
        requires_formula: false,
    };
    match budget.check(expr)? {
        CheckedInput::Rational(holes) => {
            let polynomial_relation = match formula_relation {
                RelationOp::Gt => PolynomialRelation::Greater,
                RelationOp::Ge => PolynomialRelation::GreaterOrEqual,
                RelationOp::Lt => PolynomialRelation::Less,
                RelationOp::Le => PolynomialRelation::LessOrEqual,
                RelationOp::Eq => PolynomialRelation::Equal,
                RelationOp::Ne => PolynomialRelation::NotEqual,
            };
            let constraints = lower_rational_constraints(expr, holes, polynomial_relation)?;
            solve_rational_inequalities(&constraints).map_err(|error| match error {
                RationalInequalityError::ResourceLimit(_) => SolveError::limit(error),
                _ => SolveError::invalid(error),
            })
        }
        CheckedInput::RealFormula => {
            semialgebraic::compare(expr, &Expr::integer(0), formula_relation)?
                .solve_real_set(var, CadLimits::default())
                .map_err(|error| match error {
                    GeometryError::ResourceLimit { .. }
                    | GeometryError::RealAlgebraic(RealAlgebraicError::ResourceLimit { .. }) => {
                        SolveError::limit(error)
                    }
                    _ => SolveError::invalid(error),
                })
        }
    }
}

/// A canonical union of disjoint real intervals and isolated points.
pub struct AlgebraicSet {
    pub intervals: Vec<AlgebraicInterval>,
    pub points: Vec<RealAlgebraic>,
}

pub struct AlgebraicInterval {
    pub lower: Option<RealAlgebraic>,
    pub upper: Option<RealAlgebraic>,
    pub left_open: bool,
    pub right_open: bool,
}

impl AlgebraicSet {
    pub fn from_cells(solution: RationalInequalitySolution) -> SolveResult<Self> {
        crate::check_cancelled()?;
        // Each section has the same certificate in the point and adjacent sector cells.
        let included: HashSet<_> = solution.points.iter().map(certificate).collect();
        let endpoints: HashSet<_> = solution
            .intervals
            .iter()
            .flat_map(|cell| cell.lower.iter().chain(&cell.upper))
            .map(certificate)
            .collect();
        let points = solution
            .points
            .iter()
            .filter(|root| !endpoints.contains(&certificate(root)))
            .cloned()
            .collect();

        let mut intervals: Vec<AlgebraicInterval> = Vec::new();
        for cell in &solution.intervals {
            crate::check_cancelled()?;
            let lower = cell.lower.as_ref().map(certificate);
            let left_open = lower.is_none_or(|key| !included.contains(&key));
            let right_open = cell
                .upper
                .as_ref()
                .is_none_or(|root| !included.contains(&certificate(root)));
            if let Some(previous) = intervals.last_mut()
                && !left_open
                && previous.upper.as_ref().map(certificate) == lower
            {
                previous.upper.clone_from(&cell.upper);
                previous.right_open = right_open;
            } else {
                intervals.push(AlgebraicInterval {
                    lower: cell.lower.clone(),
                    upper: cell.upper.clone(),
                    left_open,
                    right_open,
                });
            }
        }
        Ok(Self { intervals, points })
    }

    pub fn contains_expression(&self, expr: &Expr) -> SolveResult<Option<bool>> {
        if self.intervals.is_empty() && self.points.is_empty() {
            return Ok(Some(false));
        }
        let Some(rational) = expr
            .as_rational()
            .filter(|_| expr.domain_conditions().is_empty())
        else {
            return Ok(None);
        };
        let root = RealAlgebraic::from_rational(rational.clone()).map_err(SolveError::invalid)?;
        self.contains(&root).map(Some)
    }

    pub fn contains(&self, value: &RealAlgebraic) -> SolveResult<bool> {
        for point in &self.points {
            crate::check_cancelled()?;
            if point.compare(value).map_err(SolveError::invalid)? == Ordering::Equal {
                return Ok(true);
            }
        }
        for interval in &self.intervals {
            crate::check_cancelled()?;
            if let Some(lower) = &interval.lower
                && match value.compare(lower).map_err(SolveError::invalid)? {
                    Ordering::Less => true,
                    Ordering::Equal => interval.left_open,
                    Ordering::Greater => false,
                }
            {
                continue;
            }
            if let Some(upper) = &interval.upper
                && match value.compare(upper).map_err(SolveError::invalid)? {
                    Ordering::Greater => true,
                    Ordering::Equal => interval.right_open,
                    Ordering::Less => false,
                }
            {
                continue;
            }
            return Ok(true);
        }
        Ok(false)
    }
}

fn certificate(root: &RealAlgebraic) -> (&Polynomial, &BigRational, &BigRational) {
    let interval = root.isolating_interval();
    (
        root.defining_polynomial(),
        interval.lower(),
        interval.upper(),
    )
}

fn lower_rational_constraints(
    expression: &Expr,
    holes: Vec<&Expr>,
    relation: PolynomialRelation,
) -> SolveResult<Vec<PolynomialConstraint>> {
    let function =
        RationalFunction::from_expr_algebraic(expression).map_err(SolveError::invalid)?;
    let polynomial = match relation {
        PolynomialRelation::Equal | PolynomialRelation::NotEqual => function.numerator().clone(),
        // Multiplication by the square of a nonzero denominator preserves sign.
        _ => function
            .numerator()
            .mul(function.denominator())
            .map_err(SolveError::invalid)?,
    };
    let mut constraints = vec![
        PolynomialConstraint {
            polynomial,
            relation,
        },
        nonzero(function.denominator()),
    ];

    // The reduced denominator does not describe holes canceled from the source.
    for argument in holes {
        crate::check_cancelled()?;
        let guard = RationalFunction::from_expr_algebraic(argument).map_err(SolveError::invalid)?;
        constraints.extend([nonzero(guard.numerator()), nonzero(guard.denominator())]);
    }
    Ok(constraints)
}

fn nonzero(polynomial: &Polynomial) -> PolynomialConstraint {
    PolynomialConstraint {
        polynomial: polynomial.clone(),
        relation: PolynomialRelation::NotEqual,
    }
}

enum CheckedInput<'a> {
    Rational(Vec<&'a Expr>),
    RealFormula,
}

/// Bounds input before either algebraic lowering can expand the expression.
struct ComparisonInputBudget<'a> {
    variable: &'a Symbol,
    limits: RationalInequalityLimits,
    nodes: usize,
    mode: InputMode,
    requires_formula: bool,
}

/// Upper bounds on degrees and the bits of integer coefficient 1-norms
/// before cancellation, with rational coefficients cleared into the denominator.
#[derive(Default)]
struct RationalSize {
    numerator: usize,
    denominator: usize,
    bits: u64,
}

impl ComparisonInputBudget<'_> {
    fn check<'a>(mut self, expr: &'a Expr) -> SolveResult<CheckedInput<'a>> {
        // The value and every source guard each lower to two rational constraints.
        if expr.domain_conditions().len() >= self.limits.max_constraints / 2 {
            return Err(SolveError::limit(
                "too many rational inequality domain guards",
            ));
        }
        self.bound(expr, 0)?;
        let mut holes = Vec::new();
        for condition in expr.domain_conditions() {
            match condition {
                DomainCondition::NonZero(argument) => {
                    self.bound(argument, 0)?;
                    holes.push(argument);
                }
                DomainCondition::Predicate { name, args }
                    if self.mode == InputMode::RealSet
                        && matches!(
                            name.as_ref(),
                            RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
                                | REAL_RATIONAL_POWER_DOMAIN_PREDICATE
                        ) =>
                {
                    self.requires_formula = true;
                    for argument in args {
                        self.bound(argument, 0)?;
                    }
                }
                _ => {
                    return Err(SolveError::Unsupported(
                        "rational inequalities support only nonzero source domain guards",
                    ));
                }
            }
        }
        Ok(if self.requires_formula {
            CheckedInput::RealFormula
        } else {
            CheckedInput::Rational(holes)
        })
    }

    fn bound(&mut self, expr: &Expr, depth: usize) -> SolveResult<RationalSize> {
        crate::check_cancelled()?;
        self.nodes = self.nodes.checked_add(1).ok_or_else(|| {
            SolveError::limit("rational inequality expression exceeds the size limit")
        })?;
        if depth > 128 || self.nodes > self.limits.algebraic.max_polynomial_steps {
            return Err(SolveError::limit(
                "rational inequality expression exceeds the size limit",
            ));
        }
        let size = match expr.view() {
            ExprView::Rational(value) => RationalSize {
                bits: value.numer().bits().max(value.denom().bits()),
                ..RationalSize::default()
            },
            ExprView::Symbol(symbol) if symbol == self.variable => RationalSize {
                numerator: 1,
                denominator: 0,
                bits: 1,
            },
            ExprView::Symbol(symbol) => {
                return Err(SolveError::invalid(format!(
                    "rational inequality uses undeclared variable {}",
                    symbol.name()
                )));
            }
            ExprView::Add(terms) => self.fold(terms, depth, true)?,
            ExprView::Mul(factors) => self.fold(factors, depth, false)?,
            ExprView::Pow { base, exponent } => {
                let power = exponent
                    .magnitude()
                    .to_usize()
                    .filter(|&value| value <= self.limits.max_degree)
                    .ok_or_else(degree_limit)?;
                let base = self.bound(base, depth + 1)?;
                let (numerator, denominator) = if exponent.is_negative() {
                    (base.denominator, base.numerator)
                } else {
                    (base.numerator, base.denominator)
                };
                RationalSize {
                    numerator: numerator.saturating_mul(power),
                    denominator: denominator.saturating_mul(power),
                    bits: base.bits.saturating_mul(power as u64),
                }
            }
            ExprView::Function {
                function,
                args: [argument],
            } if self.mode == InputMode::RealSet
                && matches!(function.name(), "Abs" | "abs" | "Sqrt" | "sqrt") =>
            {
                self.requires_formula = true;
                self.bound(argument, depth + 1)?
            }
            ExprView::RationalPow { base, exponent }
                if self.mode == InputMode::RealSet
                    && exponent.numer().is_one()
                    && exponent.denom() == &2.into() =>
            {
                self.requires_formula = true;
                let mut size = self.bound(base, depth + 1)?;
                size.numerator = size.numerator.max(1);
                size
            }
            _ => return Err(SolveError::invalid("expected a rational expression")),
        };
        self.check_size(&size)?;
        Ok(size)
    }

    fn fold(&mut self, operands: &[Expr], depth: usize, sum: bool) -> SolveResult<RationalSize> {
        let mut size = RationalSize::default();
        for operand in operands {
            let rhs = self.bound(operand, depth + 1)?;
            size.numerator = if sum {
                size.numerator
                    .saturating_add(rhs.denominator)
                    .max(rhs.numerator.saturating_add(size.denominator))
            } else {
                size.numerator.saturating_add(rhs.numerator)
            };
            size.denominator = size.denominator.saturating_add(rhs.denominator);
            size.bits = size
                .bits
                .saturating_add(rhs.bits)
                .saturating_add(u64::from(sum));
            self.check_size(&size)?;
        }
        Ok(size)
    }

    fn check_size(&self, size: &RationalSize) -> SolveResult<()> {
        if size.numerator.saturating_add(size.denominator) > self.limits.max_degree {
            return Err(degree_limit());
        }
        if size.bits > self.limits.algebraic.max_coefficient_bits {
            return Err(SolveError::limit(
                "rational inequality exceeds the coefficient size limit",
            ));
        }
        Ok(())
    }
}

fn degree_limit() -> SolveError {
    SolveError::limit("rational inequality exceeds the degree limit")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expression_walk_uses_the_polynomial_work_budget() {
        let variable = Symbol::new("x");
        let mut budget = ComparisonInputBudget {
            variable: &variable,
            limits: RationalInequalityLimits::default(),
            nodes: 0,
            mode: InputMode::Rational,
            requires_formula: false,
        };
        budget.limits.algebraic.max_polynomial_steps = 4097;
        let x = Expr::symbol("x");
        for _ in 0..4097 {
            budget.bound(&x, 0).unwrap();
        }
        assert!(budget.bound(&x, 0).is_err());
    }
}
