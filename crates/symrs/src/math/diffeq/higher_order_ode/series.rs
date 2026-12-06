use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs_algebra::extension::{AlgExtElem, AlgebraicExtension};
use symrs_algebra::{RationalFunction, RationalFunctionError, UniPolynomial};

use super::roots::square_root;
use super::{
    HigherOrderOdeError, MAX_EXPRESSION_VISITS, OdePowerSeriesSolution, check_rational_input,
    dense_polynomial, exact_rational, polynomial_term, rational,
};
use crate::math::primitives::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::math::series::{SeriesError, taylor_series_with_center};
use crate::{DomainCondition, ExactConstant, Expr, Symbol};

const MAX_SERIES_TERMS: usize = 512;

pub(super) fn solve(
    coefficients: &[Expr],
    var: &Symbol,
    x0: &Expr,
    order: usize,
) -> Result<OdePowerSeriesSolution, HigherOrderOdeError> {
    let [p0, p1, p2] = coefficients else {
        return Err(HigherOrderOdeError::InvalidSeriesInput);
    };
    if order == 0 {
        return Err(HigherOrderOdeError::InvalidOrder);
    }
    if order > MAX_SERIES_TERMS {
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
    let mut solution = grid.solve(order, &t)?;
    solution.basis = solution
        .basis
        .map(|basis| basis.with_conditions(conditions.iter().cloned()));
    Ok(solution)
}

fn rational_grid(
    coefficients: [&Expr; 3],
    var: &Symbol,
    center: &BigRational,
) -> Result<(EulerGrid, Vec<DomainCondition>), HigherOrderOdeError> {
    let mut remaining = MAX_EXPRESSION_VISITS;
    let mut conditions = Vec::new();
    let [c, b, a] = coefficients
        .map(|p| coefficient_at_center(p, var, center, &mut remaining, &mut conditions));
    let ([c, c_den], [b, b_den], [a, a_den]) = (c?, b?, a?);
    let grid = EulerGrid::new([
        c.mul(&b_den).mul(&a_den),
        b.mul(&c_den).mul(&a_den),
        a.mul(&c_den).mul(&b_den),
    ])?;
    Ok((grid, conditions))
}

fn ordinary_grid(
    coefficients: [&Expr; 3],
    var: &Symbol,
    center: &BigRational,
    order: usize,
) -> Result<(EulerGrid, Vec<DomainCondition>), HigherOrderOdeError> {
    const MAX_ANALYTIC_JET_ENTRIES: usize = 65_536;
    let nodes = coefficients
        .iter()
        .fold(0usize, |n, p| n.saturating_add(p.node_count()));
    if nodes.saturating_mul(order) > MAX_ANALYTIC_JET_ENTRIES {
        return Err(HigherOrderOdeError::ResourceLimit(
            "analytic coefficient jets",
        ));
    }
    // The highest requested solution power is `order` (in the basis with exponent 1).
    // At an ordinary point its last recurrence row uses coefficient jets through order - 2.
    let jet_order = order.saturating_sub(2);
    let mut conditions = Vec::new();
    let mut jet = |p| {
        let series =
            taylor_series_with_center(p, var, center.clone(), jet_order).map_err(|error| {
                match error {
                    SeriesError::PowerLimitExceeded { .. }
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
    let grid = EulerGrid::new([jet(coefficients[0])?, jet(coefficients[1])?, a])?;
    Ok((grid, conditions))
}

struct EulerGrid(Vec<EulerRow>);

impl EulerGrid {
    fn new([constant, linear, quadratic]: [UniPolynomial; 3]) -> Result<Self, HigherOrderOdeError> {
        let v2 = valuation(&quadratic).ok_or(HigherOrderOdeError::InvalidOrder)?;
        if valuation(&linear).is_some_and(|v| v < v2.saturating_sub(1))
            || valuation(&constant).is_some_and(|v| v < v2.saturating_sub(2))
        {
            return Err(HigherOrderOdeError::IrregularSingularPoint);
        }
        // Divide out the common power after writing the equation in the Euler
        // operator theta=t*d/dt. Row j is the coefficient of t^j in P(t,theta).
        let polynomials = [constant, linear, quadratic];
        let max_degree = polynomials
            .iter()
            .filter_map(UniPolynomial::degree)
            .max()
            .expect("nonzero leading polynomial");
        let mut rows: Vec<_> = (0..=max_degree + 2 - v2)
            .map(|j| {
                let [c, b, a] = std::array::from_fn(|i| {
                    (j + i + v2)
                        .checked_sub(2)
                        .map_or_else(BigRational::zero, |k| polynomials[i].coefficient(k))
                });
                EulerRow {
                    linear: b - &a,
                    quadratic: a,
                    constant: c,
                }
            })
            .collect();
        rows.truncate(
            rows.iter()
                .rposition(|row| !row.is_zero())
                .expect("nonzero indicial row")
                + 1,
        );
        Ok(Self(rows))
    }

    fn solve(&self, order: usize, t: &Expr) -> Result<OdePowerSeriesSolution, HigherOrderOdeError> {
        let indicial = &self.0[0];
        let center = -&indicial.linear / (&indicial.quadratic + &indicial.quadratic);
        let gap_squared = &center * &center - &indicial.constant / &indicial.quadratic;
        let gap = square_root(gap_squared.abs());
        if !gap_squared.is_negative()
            && let Some(gap) = gap.as_rational()
        {
            return self.rational_pair(&center - gap, &center + gap, order, t);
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
        let lower = middle.sub(&field.generator()).expect("same indicial field");
        let upper = middle.add(&field.generator()).expect("same indicial field");
        assert!(indicial.value(&lower).is_zero() && indicial.value(&upper).is_zero());
        if nonreal {
            let series = Frobenius::pure(upper.clone(), self, order);
            let basis = series.oscillatory_pair(t, rational(center), gap);
            Ok(OdePowerSeriesSolution {
                basis,
                exponents: [upper.to_expr(), lower.to_expr()],
            })
        } else {
            let basis = [lower.clone(), upper.clone()]
                .map(|root| Frobenius::pure(root, self, order).expression(t));
            Ok(OdePowerSeriesSolution {
                basis,
                exponents: [lower.to_expr(), upper.to_expr()],
            })
        }
    }

    fn rational_pair(
        &self,
        lower: BigRational,
        upper: BigRational,
        order: usize,
        t: &Expr,
    ) -> Result<OdePowerSeriesSolution, HigherOrderOdeError> {
        // The trivial extension keeps the same recurrence for rational and algebraic roots.
        let field = AlgebraicExtension::new([integer(0), integer(1)], Expr::integer(0))?;
        let gap = &upper - &lower;
        let lower = field.from_rational(lower);
        let upper = field.from_rational(upper);
        let indicial = &self.0[0];
        assert!(indicial.value(&lower).is_zero() && indicial.value(&upper).is_zero());
        let exponents = [lower.to_expr(), upper.to_expr()];
        let high = Frobenius::pure(upper, self, order);
        let high_expr = high.expression(t);
        if gap.is_zero() {
            let logarithm = LogCorrection {
                other: &high,
                offset: 0,
                multiplier: field.one(),
            };
            assert!(indicial.derivative(&high.exponent).is_zero());
            let mut second = Frobenius {
                exponent: lower,
                coefficients: vec![field.zero()],
            };
            second.extend(self, order, Some(&logarithm));
            let second = Expr::add([
                second.expression(t),
                Expr::mul([high_expr.clone(), positive_log(t)]),
            ]);
            return Ok(OdePowerSeriesSolution {
                basis: [high_expr, second],
                exponents,
            });
        }
        if !gap.is_integer() {
            let low_expr = Frobenius::pure(lower, self, order).expression(t);
            return Ok(OdePowerSeriesSolution {
                basis: [low_expr, high_expr],
                exponents,
            });
        }
        let offset = gap
            .to_usize()
            .filter(|gap| *gap <= MAX_SERIES_TERMS)
            .ok_or(HigherOrderOdeError::ResourceLimit(
                "integer indicial-root gap",
            ))?;
        let mut low = Frobenius::pure(lower, self, offset);
        let obstruction = low.preceding(self, offset);
        let derivative = indicial.derivative(&high.exponent);
        let multiplier = obstruction
            .neg()
            .div(&derivative)
            .expect("distinct roots are simple");
        let logarithm = LogCorrection {
            other: &high,
            offset,
            multiplier,
        };
        assert!(
            logarithm
                .source(self, offset)
                .add(&obstruction)
                .expect("same indicial field")
                .is_zero()
        );
        low.coefficients.push(field.zero());
        low.extend(self, order, Some(&logarithm));
        low.coefficients.truncate(order);
        let mut low_expr = low.expression(t);
        if !logarithm.multiplier.is_zero() {
            low_expr = Expr::add([
                low_expr,
                Expr::mul([
                    logarithm.multiplier.to_expr(),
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
}

struct EulerRow {
    constant: BigRational,
    linear: BigRational,
    quadratic: BigRational,
}

impl EulerRow {
    fn is_zero(&self) -> bool {
        self.constant.is_zero() && self.linear.is_zero() && self.quadratic.is_zero()
    }

    fn value(&self, at: &AlgExtElem) -> AlgExtElem {
        let field = at.field();
        field
            .from_rational(self.quadratic.clone())
            .mul(at)
            .and_then(|v| v.add(&field.from_rational(self.linear.clone())))
            .and_then(|v| v.mul(at))
            .and_then(|v| v.add(&field.from_rational(self.constant.clone())))
            .expect("same indicial field")
    }

    fn derivative(&self, at: &AlgExtElem) -> AlgExtElem {
        let field = at.field();
        field
            .from_rational(&self.quadratic + &self.quadratic)
            .mul(at)
            .and_then(|v| v.add(&field.from_rational(self.linear.clone())))
            .expect("same indicial field")
    }
}

struct Frobenius {
    exponent: AlgExtElem,
    coefficients: Vec<AlgExtElem>,
}

impl Frobenius {
    fn pure(exponent: AlgExtElem, grid: &EulerGrid, length: usize) -> Self {
        let coefficients = vec![exponent.field().one()];
        let mut series = Self {
            exponent,
            coefficients,
        };
        series.extend(grid, length, None);
        series
    }

    fn extend(&mut self, grid: &EulerGrid, length: usize, logarithm: Option<&LogCorrection<'_>>) {
        for n in self.coefficients.len()..length {
            let diagonal = grid.0[0].value(&self.exponent_at(n));
            let mut remainder = self.preceding(grid, n);
            if let Some(logarithm) = logarithm {
                remainder = remainder
                    .add(&logarithm.source(grid, n))
                    .expect("same indicial field");
            }
            let term = remainder
                .neg()
                .div(&diagonal)
                .expect("the only resonant row is handled separately");
            assert!(
                diagonal
                    .mul(&term)
                    .and_then(|v| v.add(&remainder))
                    .expect("same indicial field")
                    .is_zero()
            );
            self.coefficients.push(term);
        }
    }

    fn preceding(&self, grid: &EulerGrid, n: usize) -> AlgExtElem {
        let field = self.exponent.field();
        grid.0
            .iter()
            .enumerate()
            .take(n + 1)
            .skip(1)
            .filter(|(j, row)| !row.is_zero() && !self.coefficients[n - j].is_zero())
            .fold(field.zero(), |sum, (j, row)| {
                let weight = row.value(&self.exponent_at(n - j));
                sum.add(
                    &weight
                        .mul(&self.coefficients[n - j])
                        .expect("same indicial field"),
                )
                .expect("same indicial field")
            })
    }

    fn exponent_at(&self, n: usize) -> AlgExtElem {
        self.exponent
            .add(&self.exponent.field().from_rational(integer(n)))
            .expect("same indicial field")
    }

    fn expression(&self, t: &Expr) -> Expr {
        let polynomial = self.polynomial(t, AlgExtElem::to_expr);
        let prefactor = if let Some(exponent) = self.exponent.as_rational() {
            if exponent.is_zero() {
                return polynomial;
            }
            let integer = exponent.is_integer();
            let power =
                Expr::pow_rational(t.clone(), exponent).expect("symbolic Frobenius coordinate");
            if integer {
                power
            } else {
                power.with_domain_condition(positive(t))
            }
        } else {
            Expr::apply(
                "exp",
                [Expr::mul([self.exponent.to_expr(), positive_log(t)])],
            )
        };
        Expr::mul([prefactor, polynomial])
    }

    fn oscillatory_pair(&self, t: &Expr, center: Expr, frequency: Expr) -> [Expr; 2] {
        let log = positive_log(t);
        let envelope = Expr::apply("exp", [Expr::mul([center, log.clone()])]);
        let phase = Expr::mul([frequency.clone(), log]);
        let cosine = Expr::apply("cos", [phase.clone()]);
        let sine = Expr::apply("sin", [phase]);
        let real = self.polynomial(t, |c| rational(c.coefficient(0)));
        let imaginary = Expr::mul([
            frequency,
            self.polynomial(t, |c| rational(c.coefficient(1))),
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

    fn polynomial(&self, t: &Expr, project: impl Fn(&AlgExtElem) -> Expr) -> Expr {
        Expr::add(
            self.coefficients
                .iter()
                .enumerate()
                .map(|(n, c)| polynomial_term(project(c), t, n)),
        )
    }
}

struct LogCorrection<'a> {
    other: &'a Frobenius,
    offset: usize,
    multiplier: AlgExtElem,
}

impl LogCorrection<'_> {
    fn source(&self, grid: &EulerGrid, n: usize) -> AlgExtElem {
        let field = self.multiplier.field();
        let Some(n) = n
            .checked_sub(self.offset)
            .filter(|_| !self.multiplier.is_zero())
        else {
            return field.zero();
        };
        // [P_j(theta),log t]=P_j'(theta), so no log-squared term is required.
        grid.0
            .iter()
            .enumerate()
            .take(n + 1)
            .filter(|(j, row)| !row.is_zero() && !self.other.coefficients[n - j].is_zero())
            .fold(field.zero(), |sum, (j, row)| {
                let weight = row.derivative(&self.other.exponent_at(n - j));
                sum.add(
                    &weight
                        .mul(&self.other.coefficients[n - j])
                        .expect("same indicial field"),
                )
                .expect("same indicial field")
            })
            .mul(&self.multiplier)
            .expect("same indicial field")
    }
}

fn coefficient_at_center(
    expr: &Expr,
    var: &Symbol,
    center: &BigRational,
    remaining: &mut usize,
    conditions: &mut Vec<DomainCondition>,
) -> Result<[UniPolynomial; 2], HigherOrderOdeError> {
    for condition in expr.domain_conditions() {
        let DomainCondition::NonZero(value) = condition else {
            return Err(HigherOrderOdeError::UnsupportedDomain);
        };
        if rational_function(value, var, remaining)?
            .numerator()
            .is_zero()
        {
            return Err(HigherOrderOdeError::UnsupportedDomain);
        }
        conditions.push(condition.clone());
    }
    let function = rational_function(expr, var, remaining)?;
    let numerator = dense_polynomial(
        function.numerator(),
        var,
        HigherOrderOdeError::InvalidSeriesInput,
    )?;
    let denominator = dense_polynomial(
        function.denominator(),
        var,
        HigherOrderOdeError::InvalidSeriesInput,
    )?;
    if denominator.degree() > Some(0) {
        conditions.push(DomainCondition::NonZero(function.denominator().to_expr()));
    }
    Ok([shift(&numerator, center), shift(&denominator, center)])
}

fn rational_function(
    expr: &Expr,
    var: &Symbol,
    remaining: &mut usize,
) -> Result<RationalFunction, HigherOrderOdeError> {
    check_rational_input(
        true,
        expr,
        var,
        remaining,
        &HigherOrderOdeError::InvalidSeriesInput,
    )?;
    RationalFunction::from_expr_algebraic(expr).map_err(|error| match error {
        RationalFunctionError::GcdInvariant(_) => {
            panic!("validated series coefficient failed: {error}")
        }
        _ => HigherOrderOdeError::InvalidSeriesInput,
    })
}

fn shift(polynomial: &UniPolynomial, center: &BigRational) -> UniPolynomial {
    if center.is_zero() {
        return polynomial.clone();
    }
    let Some(degree) = polynomial.degree() else {
        return UniPolynomial::zero();
    };
    let mut translated = vec![polynomial.coefficient(degree)];
    for j in (0..degree).rev() {
        translated.push(BigRational::zero());
        for i in (1..translated.len()).rev() {
            translated[i] = &translated[i] * center + &translated[i - 1];
        }
        translated[0] = &translated[0] * center + polynomial.coefficient(j);
    }
    UniPolynomial::from_coefficients(translated)
}

fn valuation(polynomial: &UniPolynomial) -> Option<usize> {
    (0..=polynomial.degree()?).find(|&j| !polynomial.coefficient(j).is_zero())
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
