use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::rational::univariate_prs::has_integer_root_in_interval;
use symrs_core::{DomainCondition, Expr, Symbol, free_symbols};

use crate::math::summation::gosper::shift_rational_function;
use crate::math::{
    GosperError, RationalFunction, gamma, gosper_antidifference, real_power,
    univariate::UniPolynomial,
};

use super::{RecurrenceSolveError, fresh_symbols, scale};

const MAX_DEGREE: usize = 128;

/// Closed form and exact nonnegative-index evaluation of a first-order recurrence.
#[derive(Clone, Debug)]
pub struct FirstOrderRecurrenceSolution {
    expression: Expr,
    initial_value: Expr,
    ratio: RationalSequence,
    inhomogeneity: Inhomogeneity,
    step_guards: Vec<UniPolynomial>,
}

impl FirstOrderRecurrenceSolution {
    /// Closed form using `Product` and, when needed, `Sum`, with inclusive `List`
    /// bounds `[index, start, end]`. Empty products and sums are one and zero.
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    /// Reports whether Gosper telescoping eliminated a nonzero forcing sum.
    pub fn uses_gosper(&self) -> bool {
        matches!(self.inhomogeneity, Inhomogeneity::Telescoped(_))
    }

    /// Evaluates the closed form with exact products, checking all steps before `index`.
    /// Indices above 16,384 return [`RecurrenceSolveError::IndexLimit`].
    pub fn value_at(&self, index: u64) -> Result<Expr, RecurrenceSolveError> {
        super::check_index(index)?;
        let mut homogeneous = BigRational::one();
        let mut sum = BigRational::zero();
        for step in (0..index).rev() {
            crate::check_cancelled()?;
            let point = BigRational::from_integer(step.into());
            if self
                .step_guards
                .iter()
                .any(|guard| guard.evaluate(&point).is_zero())
            {
                return Err(RecurrenceSolveError::SingularIndex(step));
            }
            if let Inhomogeneity::FiniteSum(increment) = &self.inhomogeneity {
                sum += &homogeneous * increment.evaluate(&point);
            }
            homogeneous *= self.ratio.evaluate(&point);
        }
        if let Inhomogeneity::Telescoped(particular) = &self.inhomogeneity {
            sum = particular.evaluate(&BigRational::from_integer(index.into()))
                - &homogeneous * particular.evaluate(&BigRational::zero());
        }
        Ok(Expr::add([
            scale(&homogeneous, self.initial_value.clone()),
            Expr::from_normalized_rational(sum),
        ]))
    }
}

/// Solves `p_next(n) * a(n+1) + p_curr(n) * a(n) = rhs(n)` for `n >= 0`.
///
/// Inputs are rational functions over Q in the given index. The solution uses the
/// exact hypergeometric product of `-p_curr/p_next`; a Gosper antidifference removes
/// the forcing sum when it yields a globally defined rational particular solution.
/// Otherwise an exact finite convolution remains, including at zeros of `p_curr`.
/// `a0 = None` supplies a fresh arbitrary constant. A value is defined only when
/// every preceding step is defined and its forward coefficient is nonzero.
pub fn rsolve_first_order_rational(
    p_next: &Expr,
    p_curr: &Expr,
    rhs: &Expr,
    var: &Symbol,
    a0: Option<&Expr>,
) -> Result<FirstOrderRecurrenceSolution, RecurrenceSolveError> {
    crate::check_cancelled()?;
    let a0_symbols = a0.map_or_else(BTreeSet::new, free_symbols);
    if a0_symbols.contains(var) {
        return Err(RecurrenceSolveError::IndexDependentInitialValue);
    }
    let mut guards = Vec::new();
    let p_next = parse_coefficient(p_next, var, &mut guards)?;
    let p_curr = parse_coefficient(p_curr, var, &mut guards)?;
    let rhs = parse_coefficient(rhs, var, &mut guards)?;
    if p_next.is_zero() {
        return Err(RecurrenceSolveError::InvalidOrder);
    }
    add_guard(&mut guards, dense(p_next.numerator(), var)?);
    let ratio = RationalFunction::zero().sub(&p_curr)?.div(&p_next)?;
    let increment = rhs.div(&p_next)?;
    let inhomogeneity = solve_inhomogeneity(&ratio, &increment, var)?;
    let ratio = RationalSequence::new(&ratio, var)?;
    let mut occupied = a0_symbols;
    occupied.insert(var.clone());
    let initial_value = a0.cloned().unwrap_or_else(|| {
        Expr::symbol(
            fresh_symbols(occupied.clone(), "C")
                .next()
                .expect("fresh constant")
                .name(),
        )
    });
    let mut names = fresh_symbols(occupied, "recurrenceIndex");
    let product_index = names.next().expect("fresh product index");
    let sum_index = names.next().expect("fresh sum index");
    let expression = render_solution(
        &ratio,
        &inhomogeneity,
        &initial_value,
        &guards,
        var,
        &product_index,
        &sum_index,
    )?;
    Ok(FirstOrderRecurrenceSolution {
        expression,
        initial_value,
        ratio,
        inhomogeneity,
        step_guards: guards,
    })
}

#[derive(Clone, Debug)]
enum Inhomogeneity {
    None,
    Telescoped(RationalSequence),
    FiniteSum(RationalSequence),
}

#[derive(Clone, Debug)]
struct RationalSequence {
    numerator: UniPolynomial,
    denominator: UniPolynomial,
}

impl RationalSequence {
    fn new(value: &RationalFunction, var: &Symbol) -> Result<Self, RecurrenceSolveError> {
        Ok(Self {
            numerator: dense(value.numerator(), var)?,
            denominator: dense(value.denominator(), var)?,
        })
    }

    fn evaluate(&self, point: &BigRational) -> BigRational {
        self.numerator.evaluate(point) / self.denominator.evaluate(point)
    }

    fn is_defined_on_nonnegative_indices(&self) -> bool {
        let degree = self.denominator.degree().expect("nonzero denominator");
        let leading = self.denominator.coefficient(degree);
        let upper = (0..degree)
            .map(|j| {
                (self.denominator.coefficient(j) / &leading)
                    .abs()
                    .ceil()
                    .to_integer()
            })
            .max()
            .unwrap_or_default()
            + 1;
        matches!(
            has_integer_root_in_interval(&self.denominator, &BigInt::zero(), &upper, 1024),
            Ok(None)
        )
    }

    fn render(&self, var: &Symbol) -> Expr {
        let numerator = self.numerator.to_polynomial(var).to_expr();
        let denominator = self.denominator.to_polynomial(var).to_expr();
        if denominator.as_rational().is_some_and(One::is_one) {
            numerator
        } else {
            // Within a finite binder the caller attaches the scoped, pointwise denominator guard.
            Expr::mul([
                numerator,
                Expr::apply("Power", [denominator, Expr::integer(-1)]),
            ])
        }
    }
}

fn solve_inhomogeneity(
    ratio: &RationalFunction,
    increment: &RationalFunction,
    var: &Symbol,
) -> Result<Inhomogeneity, RecurrenceSolveError> {
    if increment.is_zero() {
        return Ok(Inhomogeneity::None);
    }
    if !ratio.is_zero() {
        // For H(n+1)=R(n)H(n), the transformed summand is t(n)=B(n)/H(n+1).
        // Thus t(n+1)/t(n) = (B/R)(n+1)/B(n), and u(n)*B(n)/R(n) is particular.
        let quotient = increment.div(ratio)?;
        let shift = shift_rational_function(&quotient, var, 1)?.div(increment)?;
        match gosper_antidifference(&shift, var) {
            Ok(certificate) => {
                let particular =
                    RationalSequence::new(&certificate.multiplier().mul(&quotient)?, var)?;
                if particular.is_defined_on_nonnegative_indices() {
                    return Ok(Inhomogeneity::Telescoped(particular));
                }
            }
            Err(GosperError::NoRationalAntidifference { .. }) => (),
            Err(err) => return Err(err.into()),
        }
    }
    Ok(Inhomogeneity::FiniteSum(RationalSequence::new(
        increment, var,
    )?))
}

fn render_solution(
    ratio: &RationalSequence,
    inhomogeneity: &Inhomogeneity,
    initial: &Expr,
    guards: &[UniPolynomial],
    index: &Symbol,
    product_index: &Symbol,
    sum_index: &Symbol,
) -> Result<Expr, RecurrenceSolveError> {
    let start = Expr::integer(0);
    let index_expression = Expr::symbol(index.name());
    let end = Expr::add([index_expression.clone(), Expr::integer(-1)]);
    let ratio_body = ratio.render(product_index);
    let product = |start: Expr| {
        if let Some(constant) = ratio_body.as_rational() {
            if constant.is_one() {
                return Expr::integer(1);
            }
            if !constant.is_zero() {
                let count = Expr::add([
                    index_expression.clone(),
                    Expr::mul([Expr::integer(-1), start]),
                ]);
                return Expr::apply("Power", [ratio_body.clone(), count]);
            }
        }
        finite_binder(
            "Product",
            ratio_body.clone(),
            product_index,
            start,
            end.clone(),
        )
    };
    // Gamma guards may mention the outer index but must never escape a sum binder.
    let homogeneous =
        linear_product(ratio, &index_expression)?.unwrap_or_else(|| product(start.clone()));
    let expression = match inhomogeneity {
        Inhomogeneity::None => Expr::mul([initial.clone(), homogeneous]),
        Inhomogeneity::Telescoped(particular) => {
            let particular_at_zero = particular.evaluate(&BigRational::zero());
            Expr::add([
                Expr::mul([
                    homogeneous,
                    Expr::add([
                        initial.clone(),
                        Expr::from_normalized_rational(-particular_at_zero),
                    ]),
                ]),
                particular.render(index),
            ])
        }
        Inhomogeneity::FiniteSum(increment) => {
            let after_sum_index = Expr::add([Expr::symbol(sum_index.name()), Expr::integer(1)]);
            let summand = Expr::mul([increment.render(sum_index), product(after_sum_index)]);
            Expr::add([
                Expr::mul([homogeneous, initial.clone()]),
                finite_binder("Sum", summand, sum_index, start.clone(), end.clone()),
            ])
        }
    };
    Ok(expression.with_conditions(guards.iter().map(|guard| {
        DomainCondition::NonZero(finite_binder(
            "Product",
            guard.to_polynomial(product_index).to_expr(),
            product_index,
            start.clone(),
            end.clone(),
        ))
    })))
}

/// Closed form from zero. A nonpositive integral offset makes the initial
/// Gamma factor singular, so retain the original product in that case.
fn linear_product(
    ratio: &RationalSequence,
    index: &Expr,
) -> Result<Option<Expr>, RecurrenceSolveError> {
    if ratio.numerator.degree() != Some(1) || ratio.denominator.degree() != Some(0) {
        return Ok(None);
    }
    let slope = ratio.numerator.coefficient(1) / ratio.denominator.coefficient(0);
    let offset = Expr::from_normalized_rational(
        ratio.numerator.coefficient(0) / ratio.numerator.coefficient(1),
    );
    let denominator = match gamma(&offset) {
        Ok(value) => value,
        Err(
            crate::math::GammaError::Pole { .. } | crate::math::GammaError::ResourceLimit { .. },
        ) => {
            return Ok(None);
        }
        Err(error) => return Err(error.into()),
    };
    let numerator = gamma(&Expr::add([index.clone(), offset]))?;
    let power = if slope.is_one() {
        Expr::integer(1)
    } else if slope.is_negative() {
        // The exponent is an integer; real_power would require a positive base.
        Expr::apply(
            "principal_power",
            [Expr::from_normalized_rational(slope), index.clone()],
        )
    } else {
        real_power(Expr::from_normalized_rational(slope), index.clone())
    };
    Ok(Some(Expr::mul([
        power,
        numerator,
        Expr::pow(denominator, BigInt::from(-1))?,
    ])))
}

fn finite_binder(head: &str, body: Expr, variable: &Symbol, lower: Expr, upper: Expr) -> Expr {
    Expr::apply(
        head,
        [
            body,
            Expr::apply("List", [Expr::symbol(variable.name()), lower, upper]),
        ],
    )
}

fn parse_coefficient(
    expression: &Expr,
    var: &Symbol,
    guards: &mut Vec<UniPolynomial>,
) -> Result<RationalFunction, RecurrenceSolveError> {
    for condition in expression.domain_conditions() {
        let DomainCondition::NonZero(expression) = condition else {
            return Err(RecurrenceSolveError::UnsupportedRationalInput);
        };
        let value = RationalFunction::from_expr_algebraic(expression)?;
        add_guard(guards, dense(value.numerator(), var)?);
        add_guard(guards, dense(value.denominator(), var)?);
    }
    let value = RationalFunction::from_expr_algebraic(expression)?;
    add_guard(guards, dense(value.denominator(), var)?);
    dense(value.numerator(), var)?;
    Ok(value)
}

fn dense(
    polynomial: &crate::Polynomial,
    index: &Symbol,
) -> Result<UniPolynomial, RecurrenceSolveError> {
    use crate::math::univariate::PolynomialConversionError;

    UniPolynomial::from_polynomial(polynomial, index, MAX_DEGREE).map_err(|error| match error {
        PolynomialConversionError::VariableMismatch(_) => {
            RecurrenceSolveError::UnsupportedRationalInput
        }
        PolynomialConversionError::DegreeLimit { .. } => {
            RecurrenceSolveError::DegreeLimit(MAX_DEGREE)
        }
    })
}

fn add_guard(guards: &mut Vec<UniPolynomial>, guard: UniPolynomial) {
    if guard.degree() != Some(0) && !guards.contains(&guard) {
        guards.push(guard);
    }
}

#[cfg(test)]
mod tests {
    use crate::Symbol;
    use crate::math::gamma;

    use super::{Expr, rsolve_first_order_rational};

    #[test]
    fn factorial_product_renders_as_a_gamma_closed_form() {
        let n = Symbol::new("n");
        let solution = rsolve_first_order_rational(
            &Expr::integer(1),
            &Expr::mul([
                Expr::integer(-1),
                Expr::add([Expr::symbol(n.name()), Expr::integer(1)]),
            ]),
            &Expr::integer(0),
            &n,
            Some(&Expr::integer(1)),
        )
        .unwrap();
        assert_eq!(solution.value_at(0).unwrap(), Expr::integer(1));
        assert_eq!(solution.value_at(4).unwrap(), Expr::integer(24));
        assert_eq!(
            solution.expression().without_conditions(),
            gamma(&Expr::add([Expr::symbol(n.name()), Expr::integer(1)]))
                .unwrap()
                .without_conditions()
        );
    }

    #[test]
    fn cancelled_gamma_product_is_not_rendered_as_a_finite_binder() {
        let ratio = super::RationalSequence {
            numerator: super::UniPolynomial::from_coefficients(
                [5, 1].map(|n| super::BigRational::from_integer(n.into())),
            ),
            denominator: super::UniPolynomial::one(),
        };
        let token = crate::CancellationToken::new();
        token.cancel();
        let product =
            crate::with_cancellation(&token, || super::linear_product(&ratio, &Expr::symbol("n")));
        assert!(matches!(
            product,
            Err(super::RecurrenceSolveError::Gamma(
                crate::math::GammaError::Cancelled(_)
            ))
        ));
    }

    #[test]
    fn products_crossing_a_zero_stay_inside_the_sum_without_gamma_poles() {
        let n = Symbol::new("n");
        let solution = rsolve_first_order_rational(
            &Expr::integer(1),
            &Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(-1), Expr::symbol("n")]),
            ]),
            &Expr::integer(1),
            &n,
            Some(&Expr::integer(4)),
        )
        .unwrap();
        for (i, expected) in [4, -3, 1, 2].into_iter().enumerate() {
            assert_eq!(
                solution.value_at(i as u64).unwrap(),
                Expr::integer(expected)
            );
        }
        let expr = solution.expression();
        assert!(expr.domain_conditions().is_empty());
        let has_head = |name: &str| {
            expr.subexprs().any(|e| {
                matches!(e.view(), crate::ExprView::Function { function, .. } if function.name() == name)
            })
        };
        assert!(has_head("Sum") && has_head("Product"));
        assert!(!has_head("gamma"));
    }

    #[test]
    fn negative_slope_uses_an_integer_index_power_without_a_positivity_guard() {
        let n = Expr::symbol("n");
        let shifted = Expr::add([n.clone(), Expr::integer(1)]);
        let solution = rsolve_first_order_rational(
            &Expr::integer(1),
            &shifted,
            &Expr::integer(0),
            n.as_symbol().unwrap(),
            Some(&Expr::integer(1)),
        )
        .unwrap();
        let factorial = gamma(&shifted).unwrap();
        let sign = Expr::apply("principal_power", [Expr::integer(-1), n]);
        assert_eq!(solution.expression(), &Expr::mul([sign, factorial]));
        assert_eq!(solution.value_at(1).unwrap(), Expr::integer(-1));
        assert_eq!(solution.value_at(4).unwrap(), Expr::integer(24));
        assert!(matches!(
            solution.value_at(u64::MAX),
            Err(super::RecurrenceSolveError::IndexLimit(_))
        ));
    }
}
