//! Certified real roots of polynomial expressions over real radical coefficients.

use std::{cmp::Ordering, collections::HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs_core::WorkGuard;
use thiserror::Error;

use crate::math::primitives::rational_power::{
    REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE, RealPowerRequirement,
};
use crate::math::solving::real_algebraic::{
    AlgebraicPolynomialRootError, RealAlgebraic, RealAlgebraicError, RealAlgebraicLimits,
    RealAlgebraicResource, real_roots, specialize_and_isolate,
};
use crate::math::solving::real_rur::{RurError, RurOptions, solve_rur_with};
use crate::polynomial::Monomial;
use crate::{DomainCondition, Expr, ExprView, Polynomial, Symbol};

/// An invalid expression or a failed exact coefficient-field or isolation computation.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum AlgebraicExpressionRootError {
    /// The active cancellation scope was interrupted or timed out.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error(transparent)]
    Isolation(#[from] AlgebraicPolynomialRootError),
    #[error(transparent)]
    Rur(#[from] RurError),
}

/// Returns distinct real roots in ascending order, with their multiplicities.
/// Coefficients may be closed expressions built from rationals and exact real
/// powers, sums and products. Nonconstant denominators, undeclared symbols,
/// other functions and undefined real coefficients are rejected.
pub fn real_roots_of_algebraic_expression(
    expression: &Expr,
    variable: &Symbol,
) -> Result<Vec<(RealAlgebraic, u32)>, AlgebraicExpressionRootError> {
    crate::check_cancelled()?;
    AlgebraicPolynomial::lift(expression, variable)?.solve()
}

/// Evaluates a closed real radical expression to its exact [`RealAlgebraic`] value.
/// Accepts the same closed real radical/principal-branch/guard/budget class as
/// [`real_roots_of_algebraic_expression`], rejecting free symbols, unsupported functions,
/// undefined real branches, and unrelated guards.
pub fn evaluate_real_algebraic_expression(
    expression: &Expr,
) -> Result<RealAlgebraic, AlgebraicExpressionRootError> {
    crate::check_cancelled()?;
    if let Some(symbol) = expression.free_symbols_iter().next() {
        return Err(
            AlgebraicPolynomialRootError::UndeclaredVariable(symbol.name().to_owned()).into(),
        );
    }
    let target = Symbol::new("__symrs_eval_real_alg");
    let linear = Expr::add([
        Expr::symbol(target.name()),
        Expr::mul([Expr::integer(-1), expression.without_conditions()]),
    ])
    .with_conditions(expression.domain_conditions().iter().cloned());
    let mut roots = real_roots_of_algebraic_expression(&linear, &target)?;
    match roots.pop() {
        Some((value, 1)) if roots.is_empty() => Ok(value),
        _ => Err(
            AlgebraicPolynomialRootError::from(RealAlgebraicError::InvariantViolation(
                "real algebraic value is not unique",
            ))
            .into(),
        ),
    }
}

struct AlgebraicPolynomial<'a> {
    polynomial: Polynomial,
    variables: Vec<Symbol>,
    equations: Vec<Polynomial>,
    guards: Vec<(usize, RealPowerRequirement)>,
    powers: HashMap<Expr, Polynomial>,
    variable: &'a Symbol,
}

impl<'a> AlgebraicPolynomial<'a> {
    fn lift(expression: &Expr, variable: &'a Symbol) -> Result<Self, AlgebraicPolynomialRootError> {
        let mut context = LiftBudget::new(RealAlgebraicLimits::default());
        let mut lifted = Self {
            polynomial: Polynomial::zero(),
            variables: Vec::new(),
            equations: Vec::new(),
            guards: Vec::new(),
            powers: HashMap::new(),
            variable,
        };
        lifted.polynomial = lifted.lower(expression, true, &mut context)?;
        for guard in expression.domain_conditions() {
            lifted.lower_guard(guard, &mut context)?;
        }
        Ok(lifted)
    }

    fn solve(self) -> Result<Vec<(RealAlgebraic, u32)>, AlgebraicExpressionRootError> {
        if self.equations.is_empty() {
            return Ok(self.isolate(None)?);
        }
        let solution = solve_rur_with(&self.equations, &self.variables, RurOptions::reduced())?;
        let index = self.select_branch(solution.solutions())?;
        let certificate = solution
            .certificate()
            .expect("a nonempty solution set has a RUR certificate");
        // RUR tuples are in ascending parameter-root order.
        let parameter = real_roots(certificate.eliminant())
            .map_err(AlgebraicPolynomialRootError::from)?
            .into_iter()
            .nth(index)
            .expect("each RUR point has a parameter root");
        Ok(self.isolate(Some((&parameter, certificate.coordinate_polynomials())))?)
    }

    fn select_branch(
        &self,
        points: &[Vec<RealAlgebraic>],
    ) -> Result<usize, AlgebraicPolynomialRootError> {
        // Each triangular coefficient equation has one real value after its
        // principal-branch predicate, even if the RUR had to radicalize it.
        let zero = RealAlgebraic::from_rational(BigRational::zero())?;
        let mut selected = None;
        for (index, point) in points.iter().enumerate() {
            if self.accepts(point, &zero)? && selected.replace(index).is_some() {
                return Err(RealAlgebraicError::InvariantViolation(
                    "coefficient branch is not unique",
                )
                .into());
            }
        }
        selected.ok_or(AlgebraicPolynomialRootError::UndefinedCoefficient)
    }

    fn isolate(
        self,
        parameterization: Option<(&RealAlgebraic, &[Polynomial])>,
    ) -> Result<Vec<(RealAlgebraic, u32)>, AlgebraicPolynomialRootError> {
        specialize_and_isolate(
            &self.polynomial,
            self.variable,
            &self.variables,
            parameterization,
        )
    }

    fn accepts(
        &self,
        point: &[RealAlgebraic],
        zero: &RealAlgebraic,
    ) -> Result<bool, AlgebraicPolynomialRootError> {
        for &(index, requirement) in &self.guards {
            let sign = point[index].compare(zero)?;
            let holds = match requirement {
                RealPowerRequirement::Real => true,
                RealPowerRequirement::NonZero => sign != Ordering::Equal,
                RealPowerRequirement::NonNegative => sign != Ordering::Less,
                RealPowerRequirement::Positive => sign == Ordering::Greater,
            };
            if !holds {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn lower(
        &mut self,
        expression: &Expr,
        allow_variable: bool,
        context: &mut LiftBudget,
    ) -> Result<Polynomial, AlgebraicPolynomialRootError> {
        enum Step<'e> {
            Visit(&'e Expr, bool),
            Add,
            Multiply,
            Power(u32),
            Closed(&'e Expr, BigRational),
        }
        let mut pending = vec![Step::Visit(expression, allow_variable)];
        let mut values = Vec::new();
        while let Some(step) = pending.pop() {
            match step {
                Step::Visit(node, allow) => {
                    context.charge(1)?;
                    match node.view() {
                        ExprView::Rational(value) => {
                            context.check_rational(value)?;
                            values.push(constant(value));
                        }
                        ExprView::Symbol(symbol) if allow && symbol == self.variable => {
                            values.push(monomial(symbol, 1))
                        }
                        ExprView::Symbol(symbol) if allow => {
                            return Err(AlgebraicPolynomialRootError::UndeclaredVariable(
                                symbol.name().to_owned(),
                            ));
                        }
                        ExprView::Add(terms) | ExprView::Mul(terms) => {
                            let add = matches!(node.view(), ExprView::Add(_));
                            values.push(if add {
                                Polynomial::zero()
                            } else {
                                Polynomial::one()
                            });
                            for term in terms.iter().rev() {
                                pending.push(if add { Step::Add } else { Step::Multiply });
                                pending.push(Step::Visit(term, allow));
                            }
                        }
                        ExprView::Pow { base, exponent } if !exponent.is_negative() => {
                            pending.push(Step::Power(checked_exponent(exponent, context)?));
                            pending.push(Step::Visit(base, allow));
                        }
                        ExprView::Function {
                            function,
                            args: [base],
                        } if function.name() == "sqrt" => {
                            if let Some(value) = self.powers.get(node) {
                                values.push(value.clone());
                                continue;
                            }
                            pending.push(Step::Closed(node, BigRational::new(1.into(), 2.into())));
                            pending.push(Step::Visit(base, false));
                        }
                        ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
                            if let Some(value) = self.powers.get(node) {
                                values.push(value.clone());
                                continue;
                            }
                            let exponent = match node.view() {
                                ExprView::Pow { exponent, .. } => {
                                    BigRational::from_integer(exponent.clone())
                                }
                                ExprView::RationalPow { exponent, .. } => exponent.clone(),
                                _ => unreachable!("matched a power"),
                            };
                            pending.push(Step::Closed(node, exponent));
                            pending.push(Step::Visit(base, false));
                        }
                        _ => return Err(AlgebraicPolynomialRootError::UnsupportedExpression),
                    }
                }
                Step::Add => {
                    let term = values.pop().expect("sum term");
                    let sum = values.last_mut().expect("sum accumulator");
                    *sum += term;
                    check(sum, context)?;
                }
                Step::Multiply => {
                    let term = values.pop().expect("product term");
                    let product = values.last_mut().expect("product accumulator");
                    *product = multiply(product, &term, context)?;
                }
                Step::Power(degree) => {
                    let base = values.pop().expect("power base");
                    values.push(power(base, degree, context)?);
                }
                Step::Closed(node, exponent) => {
                    let base = values.pop().expect("closed power base");
                    values.push(self.lower_closed_power(node, base, &exponent, context)?);
                }
            }
        }
        Ok(values.pop().expect("lowered expression"))
    }

    fn lower_closed_power(
        &mut self,
        expression: &Expr,
        base: Polynomial,
        exponent: &BigRational,
        context: &mut LiftBudget,
    ) -> Result<Polynomial, AlgebraicPolynomialRootError> {
        let numerator = checked_exponent(&exponent.numer().abs(), context)?;
        let denominator = checked_exponent(exponent.denom(), context)?;
        let powered_base = power(base, numerator, context)?;
        let symbol = self.fresh_coordinate(context)?;
        let result_power = monomial(&symbol, denominator);
        let equation = if exponent.is_negative() {
            multiply(&result_power, &powered_base, context)? - Polynomial::one()
        } else {
            result_power - powered_base
        };
        check(&equation, context)?;
        if denominator % 2 == 0 {
            self.guards
                .push((self.equations.len(), RealPowerRequirement::NonNegative));
        }
        self.equations.push(equation);
        let value = monomial(&symbol, 1);
        self.powers.insert(expression.clone(), value.clone());
        Ok(value)
    }

    fn lower_guard(
        &mut self,
        guard: &DomainCondition,
        context: &mut LiftBudget,
    ) -> Result<(), AlgebraicPolynomialRootError> {
        let (base, requirement) = match guard {
            DomainCondition::NonZero(value) => (value, RealPowerRequirement::NonZero),
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (REAL_NONNEGATIVE_DOMAIN_PREDICATE, [base]) => {
                    (base, RealPowerRequirement::NonNegative)
                }
                (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                    let exponent = exponent
                        .as_rational()
                        .ok_or(AlgebraicPolynomialRootError::UnsupportedExpression)?;
                    (base, RealPowerRequirement::from_exponent(exponent))
                }
                _ => return Err(AlgebraicPolynomialRootError::UnsupportedExpression),
            },
        };
        let value = self.lower(base, false, context)?;
        if value.variables().is_empty() {
            let rational = value
                .terms()
                .next()
                .map_or_else(BigRational::zero, |(_, c)| c.clone());
            if !requirement.accepts_rational(&rational) {
                return Err(AlgebraicPolynomialRootError::UndefinedCoefficient);
            }
        } else if !matches!(requirement, RealPowerRequirement::Real) {
            let symbol = self.fresh_coordinate(context)?;
            self.guards.push((self.equations.len(), requirement));
            self.equations.push(monomial(&symbol, 1) - value);
        }
        Ok(())
    }

    fn fresh_coordinate(
        &mut self,
        context: &LiftBudget,
    ) -> Result<Symbol, AlgebraicPolynomialRootError> {
        let index = self.variables.len();
        if index >= context.limits.groebner.max_variables {
            return Err(AlgebraicPolynomialRootError::InputLimit(
                "coefficient system size",
            ));
        }
        let mut symbol = Symbol::new(format!("__algebraic_coefficient_{index}"));
        if &symbol == self.variable {
            symbol = Symbol::new(format!("__algebraic_coefficient_{index}_aux"));
        }
        self.variables.push(symbol.clone());
        Ok(symbol)
    }
}

fn monomial(variable: &Symbol, degree: u32) -> Polynomial {
    Polynomial {
        variables: vec![variable.clone()],
        terms: [(
            Monomial(vec![degree].into_boxed_slice()),
            BigRational::from_integer(1.into()),
        )]
        .into(),
    }
}

fn constant(value: &BigRational) -> Polynomial {
    if value.is_zero() {
        Polynomial::zero()
    } else {
        Polynomial {
            variables: Vec::new(),
            terms: [(Monomial(Box::new([])), value.clone())].into(),
        }
    }
}

fn checked_exponent(
    exponent: &BigInt,
    context: &LiftBudget,
) -> Result<u32, AlgebraicPolynomialRootError> {
    let exponent = exponent
        .to_u32()
        .ok_or_else(|| context.resource_error(RealAlgebraicResource::Degree))?;
    context.check_degree(exponent as usize)?;
    Ok(exponent)
}

fn power(
    mut base: Polynomial,
    mut exponent: u32,
    context: &mut LiftBudget,
) -> Result<Polynomial, AlgebraicPolynomialRootError> {
    let mut result = Polynomial::one();
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = multiply(&result, &base, context)?;
        }
        exponent >>= 1;
        if exponent > 0 {
            base = multiply(&base, &base, context)?;
        }
    }
    Ok(result)
}

fn multiply(
    left: &Polynomial,
    right: &Polynomial,
    context: &mut LiftBudget,
) -> Result<Polynomial, AlgebraicPolynomialRootError> {
    let work = left.term_count().saturating_mul(right.term_count());
    if work > context.limits.groebner.max_terms_per_polynomial {
        return Err(AlgebraicPolynomialRootError::InputLimit(
            "polynomial expansion",
        ));
    }
    context.charge(work)?;
    let product = left.mul(right)?;
    check(&product, context)?;
    Ok(product)
}

fn check(
    polynomial: &Polynomial,
    context: &LiftBudget,
) -> Result<(), AlgebraicPolynomialRootError> {
    if polynomial.term_count() > context.limits.groebner.max_terms_per_polynomial {
        return Err(AlgebraicPolynomialRootError::InputLimit(
            "polynomial expansion",
        ));
    }
    for (exponents, coefficient) in polynomial.terms() {
        context.check_degree(
            exponents
                .iter()
                .fold(0usize, |total, &e| total.saturating_add(e as usize)),
        )?;
        context.check_rational(coefficient)?;
    }
    Ok(())
}

struct LiftBudget {
    limits: RealAlgebraicLimits,
    steps: WorkGuard,
}

impl LiftBudget {
    fn new(limits: RealAlgebraicLimits) -> Self {
        Self {
            limits,
            steps: WorkGuard::with_limit(Some(limits.max_polynomial_steps)),
        }
    }

    fn charge(&mut self, work: usize) -> Result<(), RealAlgebraicError> {
        self.steps.charge(work).map_err(|error| {
            error.into_error(|_| self.resource_error(RealAlgebraicResource::PolynomialSteps))
        })
    }

    fn check_degree(&self, degree: usize) -> Result<(), RealAlgebraicError> {
        if degree > self.limits.max_degree {
            return Err(self.resource_error(RealAlgebraicResource::Degree));
        }
        Ok(())
    }

    fn check_rational(&self, value: &BigRational) -> Result<(), RealAlgebraicError> {
        if value.numer().bits().max(value.denom().bits()) > self.limits.max_coefficient_bits {
            return Err(self.resource_error(RealAlgebraicResource::CoefficientBits));
        }
        Ok(())
    }

    fn resource_error(&self, resource: RealAlgebraicResource) -> RealAlgebraicError {
        let limit = match resource {
            RealAlgebraicResource::Degree => self.limits.max_degree as u64,
            RealAlgebraicResource::CoefficientBits => self.limits.max_coefficient_bits,
            RealAlgebraicResource::PolynomialSteps => self.limits.max_polynomial_steps as u64,
            _ => unreachable!("only polynomial limits are used during lifting"),
        };
        RealAlgebraicError::ResourceLimit { resource, limit }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x() -> Expr {
        Expr::symbol("x")
    }

    fn sqrt(value: Expr) -> Expr {
        Expr::pow_rational(value, BigRational::new(1.into(), 2.into())).unwrap()
    }

    fn roots(expression: Expr) -> Vec<(RealAlgebraic, u32)> {
        real_roots_of_algebraic_expression(&expression, &Symbol::new("x")).unwrap()
    }

    #[test]
    fn isolates_quartic_radicals_and_excludes_the_conjugate_coefficient() {
        let two = sqrt(Expr::integer(2));
        let squared = Expr::pow(x(), 2).unwrap();
        let roots_of_difference = roots(&squared - &two);
        let expected = roots(Expr::pow(x(), 4).unwrap() - Expr::integer(2));
        assert_eq!(roots_of_difference.len(), 2);
        for ((root, multiplicity), (expected, _)) in roots_of_difference.iter().zip(expected) {
            assert_eq!(*multiplicity, 1);
            assert!(root.equals(&expected).unwrap());
            root.verify_certificate().unwrap();
        }
        assert!(roots(squared + two).is_empty());
    }

    #[test]
    fn preserves_multiplicities_when_conjugate_roots_coincide() {
        let two = sqrt(Expr::integer(2));
        let expression = Expr::mul([
            Expr::pow(x() - &two, 3).unwrap(),
            Expr::pow(x() + two, 2).unwrap(),
            x() - Expr::integer(1),
        ]);
        let result = roots(expression);
        assert_eq!(
            result.iter().map(|(_, m)| *m).collect::<Vec<_>>(),
            [2, 1, 3]
        );
        let expected = roots(Expr::mul([
            Expr::pow(x(), 2).unwrap() - Expr::integer(2),
            x() - Expr::integer(1),
        ]));
        for ((root, _), (expected, _)) in result.iter().zip(expected) {
            assert!(root.equals(&expected).unwrap());
        }
    }

    #[test]
    fn certifies_nested_and_inverted_coefficients_and_true_degree() {
        let two = sqrt(Expr::integer(2));
        let inner = &two - Expr::integer(1);
        let inverse = Expr::pow_rational(inner, BigRational::new((-1).into(), 2.into())).unwrap();
        let zero = Expr::pow(two, 2).unwrap() - Expr::integer(2);
        let result = roots(Expr::mul([zero, Expr::pow(x(), 2).unwrap()]) + x() - inverse);
        let expected = roots(
            Expr::pow(x(), 4).unwrap()
                - Expr::mul([Expr::integer(2), Expr::pow(x(), 2).unwrap()])
                - Expr::integer(1),
        );
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].1, 1);
        assert!(result[0].0.equals(&expected[1].0).unwrap());
    }

    #[test]
    fn rejects_non_algebraic_nonpolynomial_and_undefined_inputs() {
        let solve = |expression| real_roots_of_algebraic_expression(&expression, &Symbol::new("x"));
        assert_eq!(
            solve(x() - Expr::symbol("a")).unwrap_err(),
            AlgebraicPolynomialRootError::UndeclaredVariable("a".into()).into(),
        );
        for expression in [x() - Expr::apply("exp", [Expr::integer(1)]), sqrt(x())] {
            assert_eq!(
                solve(expression).unwrap_err(),
                AlgebraicPolynomialRootError::UnsupportedExpression.into(),
            );
        }
        let negative = Expr::integer(1) - sqrt(Expr::integer(2));
        assert_eq!(
            solve(x() - sqrt(negative)).unwrap_err(),
            AlgebraicPolynomialRootError::UndefinedCoefficient.into(),
        );
        let zero = Expr::pow(sqrt(Expr::integer(2)), 2).unwrap() - Expr::integer(2);
        assert_eq!(
            solve(zero).unwrap_err(),
            AlgebraicPolynomialRootError::from(RealAlgebraicError::ZeroPolynomial).into()
        );
    }

    #[test]
    fn evaluates_closed_real_algebraic_expressions_and_rejects_invalid() {
        let half = evaluate_real_algebraic_expression(&Expr::rational(3, 4).unwrap()).unwrap();
        assert!(
            half.equals(
                &RealAlgebraic::from_rational(BigRational::new(3.into(), 4.into())).unwrap()
            )
            .unwrap()
        );

        let golden = Expr::mul([
            Expr::rational(1, 2).unwrap(),
            Expr::add([Expr::integer(1), sqrt(Expr::integer(5))]),
        ]);
        let phi = evaluate_real_algebraic_expression(&golden).unwrap();
        let phi_roots = real_roots_of_algebraic_expression(
            &(Expr::pow(x(), 2).unwrap() - x() - Expr::integer(1)),
            &Symbol::new("x"),
        )
        .unwrap();
        assert!(phi.equals(&phi_roots[1].0).unwrap());

        assert_eq!(
            evaluate_real_algebraic_expression(&Expr::symbol("a")).unwrap_err(),
            AlgebraicPolynomialRootError::UndeclaredVariable("a".into()).into(),
        );
        assert_eq!(
            evaluate_real_algebraic_expression(&Expr::apply("sin", [Expr::integer(1)]))
                .unwrap_err(),
            AlgebraicPolynomialRootError::UnsupportedExpression.into(),
        );
        let negative = Expr::integer(1) - sqrt(Expr::integer(2));
        assert_eq!(
            evaluate_real_algebraic_expression(&sqrt(negative)).unwrap_err(),
            AlgebraicPolynomialRootError::UndefinedCoefficient.into(),
        );
    }

    #[test]
    fn deep_linear_expression_is_not_limited_by_call_stack_depth() {
        let mut expression = x();
        for _ in 0..140 {
            expression = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(2), expression])]);
        }
        let result = roots(expression);
        assert_eq!(result.len(), 1);
        let scale = BigInt::from(1u8) << 140usize;
        let expected = BigRational::new(BigInt::from(1u8) - &scale, scale);
        assert_eq!(result[0].0.exact_rational(), Some(expected));
    }
}
