use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs_algebra::extension::{AlgExtElem, AlgebraicExtension};
use symrs_algebra::series::frobenius::{EulerEquation, FrobeniusError};
use symrs_algebra::{
    PolynomialConversionError, RationalFunction, RationalFunctionError, UniPolynomial,
};
use symrs_core::check_cancelled;

use super::roots::square_root;
use super::{
    HigherOrderOdeError, OdePowerSeriesSolution, exact_rational, polynomial_error, polynomial_term,
    rational,
};
use crate::math::primitives::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::math::{SeriesError, taylor_series_with_center};
use crate::{DomainCondition, ExactConstant, Expr, ExprView, Symbol};

pub(super) fn solve(
    coefficients: &[Expr],
    var: &Symbol,
    x0: &Expr,
    order: usize,
) -> Result<OdePowerSeriesSolution, HigherOrderOdeError> {
    check_cancelled()?;
    let [p0, p1, p2] = coefficients else {
        return Err(HigherOrderOdeError::InvalidSeriesInput);
    };
    if order == 0 {
        return Err(HigherOrderOdeError::InvalidOrder);
    }
    if std::alloc::Layout::array::<BigRational>(order).is_err() {
        return Err(HigherOrderOdeError::ResourceLimit("series length"));
    }
    let center = exact_rational(x0, HigherOrderOdeError::InvalidSeriesInput)?;
    let (grid, conditions) = match rational_grid([p0, p1, p2], var, &center) {
        Ok(grid) => grid,
        Err(HigherOrderOdeError::InvalidSeriesInput) => {
            ordinary_grid([p0, p1, p2], var, &center, order)?
        }
        Err(error) => return Err(error),
    };
    let t = Expr::add([Expr::symbol(var.name()), rational(-center)]);
    let mut solution = solve_grid(&grid, order, &t)?;
    solution.basis = solution
        .basis
        .map(|basis| basis.with_conditions(conditions.iter().cloned()));
    Ok(solution)
}

fn rational_grid(
    coefficients: [&Expr; 3],
    var: &Symbol,
    center: &BigRational,
) -> Result<(EulerEquation<BigRational>, Vec<DomainCondition>), HigherOrderOdeError> {
    let mut conditions = Vec::new();
    let [c, b, a] = coefficients.map(|p| coefficient_fraction(p, var, &mut conditions));
    let ([c, c_den], [b, b_den], [a, a_den]) = (c?, b?, a?);
    let clear = |p: UniPolynomial, d: &UniPolynomial, e: &UniPolynomial| {
        p.try_mul(d)
            .and_then(|v| v.try_mul(e))
            .map_err(|err| polynomial_error(err, HigherOrderOdeError::InvalidSeriesInput))
    };
    let grid = euler_grid(
        [
            clear(c, &b_den, &a_den)?,
            clear(b, &c_den, &a_den)?,
            clear(a, &c_den, &b_den)?,
        ],
        center,
    )?;
    Ok((grid, conditions))
}

fn ordinary_grid(
    coefficients: [&Expr; 3],
    var: &Symbol,
    center: &BigRational,
    order: usize,
) -> Result<(EulerEquation<BigRational>, Vec<DomainCondition>), HigherOrderOdeError> {
    // The highest requested solution power is `order` (in the basis with exponent 1).
    // At an ordinary point its last recurrence row uses coefficient jets through order - 2.
    let jet_order = order.saturating_sub(2);
    let mut conditions = Vec::new();
    let mut jet = |p| {
        let series =
            taylor_series_with_center(p, var, center.clone(), jet_order).map_err(|error| {
                match error {
                    SeriesError::Cancelled(e) => e.into(),
                    SeriesError::AllocationFailed { .. }
                    | SeriesError::PowerLimitExceeded { .. }
                    | SeriesError::OrderLimitExceeded { .. } => {
                        HigherOrderOdeError::ResourceLimit("analytic coefficient jets")
                    }
                    _ => HigherOrderOdeError::InvalidSeriesInput,
                }
            })?;
        conditions.extend(series.domain_conditions().iter().cloned());
        Ok::<_, HigherOrderOdeError>(UniPolynomial::from_coefficients(
            series.coefficients().iter().cloned(),
        ))
    };
    let a = jet(coefficients[2])?;
    if a.coefficient(0).is_zero() {
        return Err(HigherOrderOdeError::InvalidSeriesInput);
    }
    let grid = euler_grid(
        [jet(coefficients[0])?, jet(coefficients[1])?, a],
        &BigRational::zero(),
    )?;
    Ok((grid, conditions))
}

fn euler_grid(
    rows: [UniPolynomial; 3],
    center: &BigRational,
) -> Result<EulerEquation<BigRational>, HigherOrderOdeError> {
    // Keep every polynomial shift: an obstruction may occur beyond the requested jet.
    let polynomials = rows.each_ref().map(UniPolynomial::coefficients);
    Ok(EulerEquation::from_polynomials(
        &polynomials,
        center,
        false,
        None,
        usize::MAX,
    )?)
}

fn solve_grid(
    grid: &EulerEquation<BigRational>,
    order: usize,
    t: &Expr,
) -> Result<OdePowerSeriesSolution, HigherOrderOdeError> {
    let (center, gap_squared) = grid.quadratic_roots()?;
    let gap = square_root(gap_squared.abs());
    if !gap_squared.is_negative()
        && let Some(gap) = gap.as_rational()
    {
        return rational_pair(grid, &center - gap, &center + gap, order, t);
    }
    let nonreal = gap_squared.is_negative();
    let generator = if nonreal {
        Expr::mul([
            Expr::exact_constant(ExactConstant::ImaginaryUnit),
            gap.clone(),
        ])
    } else {
        gap.clone()
    };
    let field = AlgebraicExtension::new([-gap_squared, integer(0), integer(1)], generator)?;
    let middle = field.from_rational(center.clone());
    let lower = middle.sub(&field.generator())?;
    let upper = middle.add(&field.generator())?;
    let equation = grid.in_extension(&field)?;
    let upper_series = equation.branches(&upper, order)?;
    if nonreal {
        let basis = oscillatory_pair(upper_series[0].coefficients(), t, rational(center), gap);
        Ok(OdePowerSeriesSolution {
            basis,
            exponents: [upper.to_expr(), lower.to_expr()],
        })
    } else {
        let lower_series = equation.branches(&lower, order)?;
        let expression = |root: &AlgExtElem, coefficients: &[AlgExtElem]| {
            let power = Expr::apply("exp", [Expr::mul([root.to_expr(), positive_log(t)])]);
            Expr::mul([power, polynomial(coefficients, t, AlgExtElem::to_expr)])
        };
        let basis = [
            expression(&lower, lower_series[0].coefficients()),
            expression(&upper, upper_series[0].coefficients()),
        ];
        Ok(OdePowerSeriesSolution {
            basis,
            exponents: [lower.to_expr(), upper.to_expr()],
        })
    }
}

fn rational_pair(
    grid: &EulerEquation<BigRational>,
    lower: BigRational,
    upper: BigRational,
    order: usize,
    t: &Expr,
) -> Result<OdePowerSeriesSolution, HigherOrderOdeError> {
    let exponents = [rational(lower.clone()), rational(upper.clone())];
    let high = grid.branches(&upper, order)?;
    let high_expr = rational_expression(&upper, high[0].coefficients(), t);
    if lower == upper {
        let second = Expr::add([
            rational_expression(&lower, high[1].coefficients(), t),
            Expr::mul([high_expr.clone(), positive_log(t)]),
        ]);
        return Ok(OdePowerSeriesSolution {
            basis: [high_expr, second],
            exponents,
        });
    }
    // Retain a full upper-root jet in the log term, even if the resonance
    // lies beyond the last regular coefficient requested at the lower root.
    let gap = &upper - &lower;
    let offset = if gap.is_integer() {
        gap.to_usize().ok_or(HigherOrderOdeError::ResourceLimit(
            "integer indicial-root gap",
        ))?
    } else {
        0
    };
    let precision = order.max(
        offset
            .checked_add(1)
            .ok_or(HigherOrderOdeError::ResourceLimit(
                "integer indicial-root gap",
            ))?,
    );
    let low = grid.branches(&lower, precision)?;
    let mut low_expr = rational_expression(&lower, &low[0].coefficients()[..order], t);
    if let Some(log) = low[0].log_coefficients().first() {
        low_expr = Expr::add([
            low_expr,
            Expr::mul([
                rational(log[offset].clone()),
                high_expr.clone(),
                positive_log(t),
            ]),
        ]);
    }
    Ok(OdePowerSeriesSolution {
        basis: [low_expr, high_expr],
        exponents,
    })
}

fn rational_expression(exponent: &BigRational, coefficients: &[BigRational], t: &Expr) -> Expr {
    let series = polynomial(coefficients, t, |x| rational(x.clone()));
    if exponent.is_zero() {
        return series;
    }
    let mut power =
        Expr::pow_rational(t.clone(), exponent.clone()).expect("symbolic Frobenius coordinate");
    if !exponent.is_integer() {
        power = power.with_domain_condition(positive(t));
    }
    Expr::mul([power, series])
}

fn oscillatory_pair(
    coefficients: &[AlgExtElem],
    t: &Expr,
    center: Expr,
    frequency: Expr,
) -> [Expr; 2] {
    let log = positive_log(t);
    let envelope = Expr::apply("exp", [Expr::mul([center, log.clone()])]);
    let phase = Expr::mul([frequency.clone(), log]);
    let cosine = Expr::apply("cos", [phase.clone()]);
    let sine = Expr::apply("sin", [phase]);
    let real = polynomial(coefficients, t, |c| rational(c.coefficient(0)));
    let imaginary = Expr::mul([
        frequency,
        polynomial(coefficients, t, |c| rational(c.coefficient(1))),
    ]);
    [
        Expr::mul([
            envelope.clone(),
            Expr::add([
                Expr::mul([real.clone(), cosine.clone()]),
                Expr::mul([Expr::integer(-1), imaginary.clone(), sine.clone()]),
            ]),
        ]),
        Expr::mul([
            envelope,
            Expr::add([Expr::mul([real, sine]), Expr::mul([imaginary, cosine])]),
        ]),
    ]
}

fn polynomial<C>(coefficients: &[C], t: &Expr, project: impl Fn(&C) -> Expr) -> Expr {
    Expr::add(
        coefficients
            .iter()
            .enumerate()
            .map(|(n, c)| polynomial_term(project(c), t, n)),
    )
}

fn coefficient_fraction(
    expr: &Expr,
    var: &Symbol,
    conditions: &mut Vec<DomainCondition>,
) -> Result<[UniPolynomial; 2], HigherOrderOdeError> {
    for condition in expr.domain_conditions() {
        let DomainCondition::NonZero(value) = condition else {
            return Err(HigherOrderOdeError::UnsupportedDomain);
        };
        if rational_function(value, var)?.numerator().is_zero() {
            return Err(HigherOrderOdeError::UnsupportedDomain);
        }
        conditions.push(condition.clone());
    }
    let function = rational_function(expr, var)?;
    let dense = |p| {
        UniPolynomial::from_polynomial(p, var, usize::MAX).map_err(|error| match error {
            PolynomialConversionError::VariableMismatch(_) => {
                HigherOrderOdeError::InvalidSeriesInput
            }
            PolynomialConversionError::DegreeLimit { .. } => {
                HigherOrderOdeError::ResourceLimit("dense series coefficient")
            }
        })
    };
    let numerator = dense(function.numerator())?;
    let denominator = dense(function.denominator())?;
    if denominator.degree() > Some(0) {
        conditions.push(DomainCondition::NonZero(function.denominator().to_expr()));
    }
    Ok([numerator, denominator])
}

fn rational_function(expr: &Expr, var: &Symbol) -> Result<RationalFunction, HigherOrderOdeError> {
    for node in expr.subexprs() {
        check_cancelled()?;
        match node.view() {
            ExprView::Rational(q) => {
                super::validate_rational(q, &HigherOrderOdeError::InvalidSeriesInput)?
            }
            ExprView::Symbol(name) if name != var => {
                return Err(HigherOrderOdeError::InvalidSeriesInput);
            }
            _ => {}
        }
    }
    RationalFunction::from_expr_algebraic(expr).map_err(|error| match error {
        RationalFunctionError::Polynomial(e) => {
            polynomial_error(e, HigherOrderOdeError::InvalidSeriesInput)
        }
        RationalFunctionError::ExponentOverflow => {
            HigherOrderOdeError::ResourceLimit("rational-function exponent")
        }
        RationalFunctionError::GcdInvariant(_) => HigherOrderOdeError::VerificationFailed,
        _ => HigherOrderOdeError::InvalidSeriesInput,
    })
}

fn integer(value: impl Into<num_bigint::BigInt>) -> BigRational {
    BigRational::from_integer(value.into())
}

fn positive(t: &Expr) -> DomainCondition {
    DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [t.clone()])
}

fn positive_log(t: &Expr) -> Expr {
    Expr::apply("log", [t.clone()]).with_domain_condition(positive(t))
}

impl From<FrobeniusError> for HigherOrderOdeError {
    fn from(error: FrobeniusError) -> Self {
        match error {
            FrobeniusError::Cancelled(e) => e.into(),
            FrobeniusError::Extension(e) => e.into(),
            FrobeniusError::InvalidOrder => Self::InvalidOrder,
            FrobeniusError::IrregularPoint => Self::IrregularSingularPoint,
            FrobeniusError::LimitExceeded(reason) => Self::ResourceLimit(reason),
            _ => Self::InvalidSeriesInput,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resonance_outside_the_regular_jet_retains_the_upper_log_branch() {
        let x = Expr::symbol("x");
        let x2 = Expr::pow(x.clone(), 2).unwrap();
        let solution = solve(&[&x2 - 1, x, x2], &Symbol::new("x"), &Expr::integer(0), 1).unwrap();
        let log = Expr::apply("log", [Expr::symbol("x")]);
        assert!(solution.basis()[0].subexprs().any(|node| node == &log));
    }

    #[test]
    fn ordinary_series_has_no_private_term_cap() {
        let solution = solve(
            &[Expr::integer(0), Expr::integer(0), Expr::integer(1)],
            &Symbol::new("x"),
            &Expr::integer(0),
            1024,
        )
        .unwrap();
        assert_eq!(solution.basis(), &[Expr::integer(1), Expr::symbol("x")]);
    }
}
