//! Exact rational charts of quadratic radical covers.

use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationError, MultivariateFactorizationOutcome,
    MultivariateFactorizationResourceLimit, factor_multivariate_polynomial,
};
use symrs_algebra::{Monomial, Polynomial, RationalFunction, RationalFunctionError};
use symrs_core::{Expr, ExprError, Symbol, substitute};
use thiserror::Error;

use super::rational::{integer, polynomial_partial};

/// A proposed affine point `(x, y)` on the signed cover `y² = Q(x)`.
/// Coordinates may depend rationally on spectator symbols.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RationalPoint {
    x: RationalFunction,
    root: RationalFunction,
}

/// A certified rational chart of one quadratic cover.
///
/// The root map represents a signed coordinate on the cover, not the
/// principal square root for arbitrary arguments. The certificate is in the
/// rational-function field; it does not certify specialization, absence of
/// poles along a contour, or compatibility with a different radical cover.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuadraticRationalization {
    variable: Symbol,
    parameter: Symbol,
    radicand: RationalFunction,
    variable_map: RationalFunction,
    root_map: RationalFunction,
    jacobian: RationalFunction,
}

/// A single nonlinear obstruction in the selected integration variable.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum RationalizationHint<'a> {
    Quadratic {
        polynomial: &'a Polynomial,
        /// The root of this discriminant, not the root of the factor itself,
        /// is needed to split the factor over the spectator field. If the
        /// discriminant (or its certified square-free part) is a quadratic
        /// polynomial in another coordinate, try [`QuadraticRationalization::discover`]
        /// or [`QuadraticRationalization::from_point`] in that coordinate.
        discriminant: RationalFunction,
        discovery: QuadraticDiscovery,
    },
    /// Degree alone does not determine the geometry of the cover.
    HigherDegree {
        polynomial: &'a Polynomial,
        degree: u32,
    },
}

/// Outcome of the two exact point-discovery tests on a quadratic obstruction.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum QuadraticDiscovery {
    Parametrized(Box<QuadraticRationalization>),
    /// Neither tested coefficient gives a rational point; other points may exist.
    NoDiscoveredPoint,
    /// The conic degenerates. No smooth quadratic-cover chart was attempted.
    Singular,
}

/// Invalid input or an unsatisfied requirement of exact quadratic rationalization.
#[derive(Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum RationalizationError {
    #[error("malformed sparse polynomial")]
    MalformedPolynomial,
    #[error("quadratic cover expected; degree in the integration variable is {degree}")]
    NotQuadratic { degree: u32 },
    #[error("the rationalization parameter {0:?} must be fresh")]
    ParameterCollision(Symbol),
    #[error("the supplied coordinate must be independent of {0:?}")]
    CoordinateDependsOnVariable(Symbol),
    #[error("the supplied point is not on the quadratic cover")]
    PointOffCover,
    #[error("the quadratic has zero discriminant; smooth conic rationalization does not apply")]
    SingularQuadratic,
    #[error("neither x=0 nor infinity yielded a rational point")]
    NoDiscoveredPoint,
    #[error("coefficient square test reached its exact factorization limit: {0:?}")]
    SquareTestLimit(MultivariateFactorizationResourceLimit),
    #[error("exact rationalization certificate failed: {0}")]
    Certificate(&'static str),
    #[error(transparent)]
    Factorization(#[from] MultivariateFactorizationError),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl RationalPoint {
    /// Supplies a candidate point. The chart constructor checks its equation.
    pub fn new(x: RationalFunction, root: RationalFunction) -> Self {
        Self { x, root }
    }
}

impl QuadraticRationalization {
    /// Parametrizes a nonsingular `y² = Q(x)` by lines through a supplied point.
    /// `t` is the slope `(y - y₀)/(x - x₀)`; the signed ordinate `y₀` is part of
    /// the chart. The fresh parameter and the replaced variable must not occur
    /// in either coordinate of the point.
    pub fn from_point(
        radicand: &Polynomial,
        variable: &Symbol,
        parameter: &Symbol,
        point: &RationalPoint,
    ) -> Result<Self, RationalizationError> {
        let quadratic = Quadratic::from_polynomial(radicand, variable, parameter)?;
        if quadratic.discriminant()?.is_zero() {
            return Err(RationalizationError::SingularQuadratic);
        }
        validate_coordinate(&point.x, variable, parameter)?;
        validate_coordinate(&point.root, variable, parameter)?;
        if point.root.pow(2)? != quadratic.evaluate(&point.x)? {
            return Err(RationalizationError::PointOffCover);
        }
        quadratic.finite_chart(variable, parameter, point)
    }

    /// Searches for a point at `x=0` or at projective infinity by exactly
    /// testing the constant and leading coefficients for squares. Rational
    /// constants are tested first, then symbolic coefficients (in either case
    /// testing `x=0` before infinity). The lexicographically leading coefficient
    /// of the chosen square root is nonnegative. Failing these tests does not
    /// rule out a rational point elsewhere.
    /// If one symbolic square test reaches its factorization limit, the other
    /// is still tried; without a successful chart the limit is reported.
    pub fn discover(
        radicand: &Polynomial,
        variable: &Symbol,
        parameter: &Symbol,
    ) -> Result<Self, RationalizationError> {
        let quadratic = Quadratic::from_polynomial(radicand, variable, parameter)?;
        quadratic.discover(variable, parameter, &quadratic.discriminant()?)
    }

    /// Parametrizes the threshold (Landau) radical `y² = (x - first)(x - second)`
    /// with `x=(first+second)/2 − (second−first)(t+1/t)/4` and
    /// `y=(second−first)(1/t−t)/4`. The signed root vanishes at `t=1`
    /// over `x=first`. Endpoints must be distinct rational functions
    /// independent of `x` and `t`; no real ordering is assumed.
    pub fn threshold(
        variable: &Symbol,
        parameter: &Symbol,
        first: &RationalFunction,
        second: &RationalFunction,
    ) -> Result<Self, RationalizationError> {
        ensure_distinct(variable, parameter)?;
        validate_coordinate(first, variable, parameter)?;
        validate_coordinate(second, variable, parameter)?;
        if first == second {
            return Err(RationalizationError::SingularQuadratic);
        }
        let center = first.add(second)?.div(&integer(2))?;
        let scale = second.sub(first)?.div(&integer(4))?;
        let t = RationalFunction::variable(parameter.clone());
        let inv = t.reciprocal()?;
        let x_map = center.sub(&scale.mul(&t.add(&inv)?)?)?;
        let y_map = scale.mul(&inv.sub(&t)?)?;
        let x = RationalFunction::variable(variable.clone());
        let quadratic = Quadratic {
            a: RationalFunction::one(),
            b: first.add(second)?.neg(),
            c: first.mul(second)?,
            radicand: x.sub(first)?.mul(&x.sub(second)?)?,
        };
        quadratic.certify(variable, parameter, x_map, y_map)
    }

    /// Original variable replaced by this chart.
    pub fn variable(&self) -> &Symbol {
        &self.variable
    }

    /// Fresh rational parameter of the chart.
    pub fn parameter(&self) -> &Symbol {
        &self.parameter
    }

    /// Original radicand `Q(x)`.
    pub fn radicand(&self) -> &RationalFunction {
        &self.radicand
    }

    /// Substitution `x(t)`.
    pub fn variable_map(&self) -> &RationalFunction {
        &self.variable_map
    }

    /// Signed square-root coordinate `y(t)`.
    pub fn root_map(&self) -> &RationalFunction {
        &self.root_map
    }

    /// Signed derivative `dx/dt`.
    pub fn jacobian(&self) -> &RationalFunction {
        &self.jacobian
    }

    /// Substitutes `x(t)` in a rational function. Does not multiply by the
    /// Jacobian, substitute an independent radical, or retain source-domain holes.
    pub fn pullback(
        &self,
        value: &RationalFunction,
    ) -> Result<RationalFunction, RationalizationError> {
        validate_function(value)?;
        ensure_parameter_absent(value, &self.parameter)?;
        Ok(substitute_variable(
            value,
            &self.variable,
            &self.variable_map,
        )?)
    }

    pub(super) fn pullback_density<'a>(
        &self,
        integrand: &Expr,
        radicals: impl IntoIterator<Item = (&'a Expr, &'a BigInt)>,
    ) -> Result<Expr, RationalizationError> {
        let mut replacements = HashMap::from([(
            Expr::symbol(self.variable.name()),
            self.variable_map.to_expr()?,
        )]);
        let root = self.root_map.to_expr()?;
        for (node, exponent) in radicals {
            replacements.insert(node.clone(), Expr::pow(root.clone(), exponent.clone())?);
        }
        Ok(Expr::mul([
            self.jacobian.to_expr()?,
            substitute(integrand, &replacements)?,
        ]))
    }

    /// Certifies an increasing bijection `(0, ∞) → (0, ∞)` and the positive
    /// square root for the exact coefficient class used by the integration retry.
    pub(super) fn positive_half_line(
        radicand: &Polynomial,
        variable: &Symbol,
        parameter: &Symbol,
    ) -> Result<Option<Self>, RationalizationError> {
        if checked_degree(radicand, variable, parameter)? != 2 {
            return Ok(None);
        }
        let quadratic = Quadratic::split(radicand, variable);
        let (Some(a), Some(b), Some(c)) = (
            quadratic.a.as_rational(),
            quadratic.b.as_rational(),
            quadratic.c.as_rational(),
        ) else {
            return Ok(None);
        };
        let (Some(a_root), Some(c_root)) = (rational_square_root(&a), rational_square_root(&c))
        else {
            return Ok(None);
        };
        let twice_c = &c_root + &c_root;
        if a_root.is_zero() || b <= -(&a_root * &twice_c) {
            return Ok(None);
        }

        let t = RationalFunction::variable(parameter.clone());
        let a_root = RationalFunction::from_rational(a_root);
        let c_value = RationalFunction::from_rational(c_root);
        let (x, slope) = if c_value.is_zero() {
            // x = b t²/(2 A t + 1), increasing from zero to infinity.
            let slope = a_root.add(&t.reciprocal()?)?;
            let b = RationalFunction::from_rational(b);
            let x = b
                .mul(&t.pow(2)?)?
                .div(&integer(2).mul(&a_root)?.mul(&t)?.add(&integer(1))?)?;
            (x, slope)
        } else {
            // D > -2A. With u=A+D/(1+t), x=2Ct/(u+A) and x′ has the sign
            // of 2A+D(1+2t)/(1+t)² > 0. The positive ordinate at t=0
            // cannot change sign since Q(x)=(Ax-C)²+(b+2AC)x on x>0.
            let scale = RationalFunction::from_rational(twice_c.clone());
            let d = RationalFunction::from_rational(b / twice_c).sub(&a_root)?;
            let slope = a_root.add(&d.div(&integer(1).add(&t)?)?)?;
            (scale.mul(&t)?.div(&slope.add(&a_root)?)?, slope)
        };
        let root = c_value.add(&slope.mul(&x)?)?;
        Ok(Some(quadratic.certify(variable, parameter, x, root)?))
    }
}

pub(super) fn quadratic_discriminant(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> Result<Option<Polynomial>, RationalizationError> {
    validate_polynomial(polynomial)?;
    if degree_in(polynomial, variable) != 2 {
        return Ok(None);
    }
    let discriminant = Quadratic::split(polynomial, variable).discriminant()?;
    Ok(Some(discriminant.to_polynomial()?))
}

pub(super) fn obstruction_hint<'a>(
    polynomial: &'a Polynomial,
    variable: &Symbol,
    parameter: &Symbol,
) -> Result<Option<RationalizationHint<'a>>, RationalizationError> {
    let degree = checked_degree(polynomial, variable, parameter)?;
    match degree {
        0 | 1 => Ok(None),
        2 => {
            let quadratic = Quadratic::split(polynomial, variable);
            let discriminant = quadratic.discriminant()?;
            let discovery = match quadratic.discover(variable, parameter, &discriminant) {
                Ok(chart) => QuadraticDiscovery::Parametrized(Box::new(chart)),
                Err(RationalizationError::NoDiscoveredPoint) => {
                    QuadraticDiscovery::NoDiscoveredPoint
                }
                Err(RationalizationError::SingularQuadratic) => QuadraticDiscovery::Singular,
                Err(error) => return Err(error),
            };
            Ok(Some(RationalizationHint::Quadratic {
                polynomial,
                discriminant,
                discovery,
            }))
        }
        degree => Ok(Some(RationalizationHint::HigherDegree {
            polynomial,
            degree,
        })),
    }
}

struct Quadratic {
    a: RationalFunction,
    b: RationalFunction,
    c: RationalFunction,
    radicand: RationalFunction,
}

impl Quadratic {
    fn from_polynomial(
        polynomial: &Polynomial,
        variable: &Symbol,
        parameter: &Symbol,
    ) -> Result<Self, RationalizationError> {
        let degree = checked_degree(polynomial, variable, parameter)?;
        if degree != 2 {
            return Err(RationalizationError::NotQuadratic { degree });
        }
        Ok(Self::split(polynomial, variable))
    }

    fn split(polynomial: &Polynomial, variable: &Symbol) -> Self {
        let index = polynomial
            .variables
            .binary_search(variable)
            .expect("positive degree contains the variable");
        let mut variables = polynomial.variables.clone();
        variables.remove(index);
        let mut terms: [_; 3] = std::array::from_fn(|_| BTreeMap::new());
        for (powers, value) in polynomial.terms() {
            let degree = powers[index] as usize;
            let coefficient = powers[..index]
                .iter()
                .chain(&powers[index + 1..])
                .copied()
                .collect();
            terms[degree].insert(Monomial(coefficient), value.clone());
        }
        let [c, b, a] = terms.map(|terms| {
            RationalFunction::from_polynomial(Polynomial {
                variables: variables.clone(),
                terms,
            })
        });
        Self {
            a,
            b,
            c,
            radicand: RationalFunction::from_polynomial(polynomial.clone()),
        }
    }

    fn discriminant(&self) -> Result<RationalFunction, RationalFunctionError> {
        self.b.pow(2)?.sub(&integer(4).mul(&self.a)?.mul(&self.c)?)
    }

    fn evaluate(&self, x: &RationalFunction) -> Result<RationalFunction, RationalFunctionError> {
        self.a.mul(x)?.add(&self.b)?.mul(x)?.add(&self.c)
    }

    fn discover(
        &self,
        variable: &Symbol,
        parameter: &Symbol,
        discriminant: &RationalFunction,
    ) -> Result<QuadraticRationalization, RationalizationError> {
        if discriminant.is_zero() {
            return Err(RationalizationError::SingularQuadratic);
        }
        let candidates = [(&self.c, true), (&self.a, false)];
        let mut exhausted = None;
        for constants in [true, false] {
            for (coefficient, finite) in candidates {
                if coefficient.as_rational().is_some() != constants {
                    continue;
                }
                let root = match coefficient_square_root(coefficient) {
                    Ok(Some(root)) => root,
                    Ok(None) => continue,
                    Err(RationalizationError::SquareTestLimit(limit)) => {
                        exhausted.get_or_insert(limit);
                        continue;
                    }
                    Err(error) => return Err(error),
                };
                return if finite {
                    self.finite_chart(
                        variable,
                        parameter,
                        &RationalPoint::new(RationalFunction::zero(), root),
                    )
                } else {
                    self.infinity_chart(variable, parameter, &root)
                };
            }
        }
        Err(exhausted.map_or(
            RationalizationError::NoDiscoveredPoint,
            RationalizationError::SquareTestLimit,
        ))
    }

    fn finite_chart(
        &self,
        variable: &Symbol,
        parameter: &Symbol,
        point: &RationalPoint,
    ) -> Result<QuadraticRationalization, RationalizationError> {
        let t = RationalFunction::variable(parameter.clone());
        let twice = integer(2);
        let dx = twice
            .mul(&self.a)?
            .mul(&point.x)?
            .add(&self.b)?
            .sub(&twice.mul(&point.root)?.mul(&t)?)?
            .div(&t.pow(2)?.sub(&self.a)?)?;
        let x = point.x.add(&dx)?;
        let root = point.root.add(&t.mul(&dx)?)?;
        self.certify(variable, parameter, x, root)
    }

    fn infinity_chart(
        &self,
        variable: &Symbol,
        parameter: &Symbol,
        leading_root: &RationalFunction,
    ) -> Result<QuadraticRationalization, RationalizationError> {
        let t = RationalFunction::variable(parameter.clone());
        // Lines y = leading_root * x + t pass through the selected point at infinity.
        let x = self
            .c
            .sub(&t.pow(2)?)?
            .div(&integer(2).mul(leading_root)?.mul(&t)?.sub(&self.b)?)?;
        let root = leading_root.mul(&x)?.add(&t)?;
        self.certify(variable, parameter, x, root)
    }

    fn certify(
        &self,
        variable: &Symbol,
        parameter: &Symbol,
        x: RationalFunction,
        root: RationalFunction,
    ) -> Result<QuadraticRationalization, RationalizationError> {
        if substitute_variable(&self.radicand, variable, &x)? != root.pow(2)? {
            return Err(RationalizationError::Certificate(
                "root map does not square to the substituted radicand",
            ));
        }
        let jacobian = quotient_derivative(&x, parameter)?;
        if jacobian.is_zero() {
            return Err(RationalizationError::Certificate(
                "variable map is constant in the parameter",
            ));
        }
        Ok(QuadraticRationalization {
            variable: variable.clone(),
            parameter: parameter.clone(),
            radicand: self.radicand.clone(),
            variable_map: x,
            root_map: root,
            jacobian,
        })
    }
}

fn substitute_variable(
    value: &RationalFunction,
    variable: &Symbol,
    replacement: &RationalFunction,
) -> Result<RationalFunction, RationalFunctionError> {
    value.substitute(&HashMap::from([(variable.clone(), replacement.clone())]))
}

fn checked_degree(
    polynomial: &Polynomial,
    variable: &Symbol,
    parameter: &Symbol,
) -> Result<u32, RationalizationError> {
    ensure_distinct(variable, parameter)?;
    validate_polynomial(polynomial)?;
    if polynomial.variables.binary_search(parameter).is_ok() {
        return Err(RationalizationError::ParameterCollision(parameter.clone()));
    }
    Ok(degree_in(polynomial, variable))
}

fn degree_in(polynomial: &Polynomial, variable: &Symbol) -> u32 {
    polynomial
        .variables
        .binary_search(variable)
        .ok()
        .map_or(0, |index| {
            polynomial
                .terms()
                .map(|(powers, _)| powers[index])
                .max()
                .unwrap_or(0)
        })
}

fn validate_polynomial(polynomial: &Polynomial) -> Result<(), RationalizationError> {
    if !polynomial
        .variables
        .is_sorted_by(|left, right| left < right)
        || polynomial.terms().any(|(powers, coefficient)| {
            powers.len() != polynomial.variables.len() || !canonical_nonzero(coefficient)
        })
    {
        return Err(RationalizationError::MalformedPolynomial);
    }
    Ok(())
}

fn canonical_nonzero(value: &BigRational) -> bool {
    if value.numer().is_zero() || !value.denom().is_positive() {
        return false;
    }
    let normalized = value.reduced();
    normalized.numer() == value.numer() && normalized.denom() == value.denom()
}

fn ensure_distinct(variable: &Symbol, parameter: &Symbol) -> Result<(), RationalizationError> {
    if variable == parameter {
        return Err(RationalizationError::ParameterCollision(parameter.clone()));
    }
    Ok(())
}

fn validate_coordinate(
    value: &RationalFunction,
    variable: &Symbol,
    parameter: &Symbol,
) -> Result<(), RationalizationError> {
    validate_function(value)?;
    ensure_parameter_absent(value, parameter)?;
    if depends_on(value, variable) {
        return Err(RationalizationError::CoordinateDependsOnVariable(
            variable.clone(),
        ));
    }
    Ok(())
}

fn validate_function(value: &RationalFunction) -> Result<(), RationalizationError> {
    validate_polynomial(value.numerator())?;
    validate_polynomial(value.denominator())?;
    Ok(())
}

fn ensure_parameter_absent(
    value: &RationalFunction,
    parameter: &Symbol,
) -> Result<(), RationalizationError> {
    if depends_on(value, parameter) {
        return Err(RationalizationError::ParameterCollision(parameter.clone()));
    }
    Ok(())
}

fn depends_on(value: &RationalFunction, symbol: &Symbol) -> bool {
    [value.numerator(), value.denominator()]
        .iter()
        .any(|poly| poly.variables.binary_search(symbol).is_ok())
}

fn coefficient_square_root(
    value: &RationalFunction,
) -> Result<Option<RationalFunction>, RationalizationError> {
    if let Some(constant) = value.as_rational() {
        return Ok(rational_square_root(&constant).map(RationalFunction::from_rational));
    }
    // A polynomial can only be a square of a rational function if it is also
    // a square in the polynomial UFD. Coefficient splitting embeds polynomials.
    debug_assert!(
        value.denominator().variables().is_empty() && value.denominator().term_count() == 1
    );
    let factorization = match factor_multivariate_polynomial(value.numerator())? {
        MultivariateFactorizationOutcome::Complete(factorization) => factorization,
        MultivariateFactorizationOutcome::Zero => {
            return Err(RationalizationError::Certificate(
                "nonconstant coefficient factored as zero",
            ));
        }
        MultivariateFactorizationOutcome::ResourceExhausted(limit) => {
            return Err(RationalizationError::SquareTestLimit(limit));
        }
    };
    let Some(unit) = rational_square_root(factorization.unit()) else {
        return Ok(None);
    };
    let mut root = RationalFunction::from_rational(unit);
    for factor in factorization.factors() {
        let multiplicity = factor.multiplicity();
        if multiplicity % 2 != 0 {
            return Ok(None);
        }
        root = root.mul(
            &RationalFunction::from_polynomial(factor.polynomial().clone())
                .pow(multiplicity / 2)?,
        )?;
    }
    if root.pow(2)? != *value {
        return Err(RationalizationError::Certificate(
            "coefficient square root failed verification",
        ));
    }
    Ok(Some(root))
}

fn rational_square_root(value: &BigRational) -> Option<BigRational> {
    if value.is_negative() {
        return None;
    }
    let (numerator, denominator) = (value.numer().sqrt(), value.denom().sqrt());
    (&numerator * &numerator == *value.numer() && &denominator * &denominator == *value.denom())
        .then(|| BigRational::new(numerator, denominator))
}

fn quotient_derivative(
    value: &RationalFunction,
    parameter: &Symbol,
) -> Result<RationalFunction, RationalFunctionError> {
    let numerator = value.numerator();
    let denominator = value.denominator();
    let left = polynomial_partial(numerator, parameter).mul(denominator)?;
    let right = numerator.mul(&polynomial_partial(denominator, parameter))?;
    let negative_right = RationalFunction::from_polynomial(right).neg();
    let derivative = left.add(negative_right.numerator());
    RationalFunction::new(derivative, denominator.mul(denominator)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::Expr;

    fn polynomial(expr: Expr) -> Polynomial {
        Polynomial::from_expr(&expr).unwrap()
    }

    fn radicand(variable: &Symbol, a: i64, b: i64, c: i64) -> Polynomial {
        let x = Expr::symbol(variable.name());
        polynomial(Expr::add([
            Expr::mul([Expr::integer(a), Expr::pow(x.clone(), 2).unwrap()]),
            Expr::mul([Expr::integer(b), x]),
            Expr::integer(c),
        ]))
    }

    fn at(value: &RationalFunction, variable: &Symbol, point: i64) -> BigRational {
        value
            .evaluate(&HashMap::from([(
                variable.clone(),
                BigRational::from_integer(point.into()),
            )]))
            .unwrap()
    }

    fn ratio(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    #[test]
    fn supplied_point_checks_curve_and_selects_signed_ordinate() {
        let (x, t) = (Symbol::new("x"), Symbol::new("t"));
        let q = radicand(&x, 2, 0, 2);
        assert_eq!(
            QuadraticRationalization::discover(&q, &x, &t),
            Err(RationalizationError::NoDiscoveredPoint)
        );
        for ordinate in [-2, 2] {
            let chart = QuadraticRationalization::from_point(
                &q,
                &x,
                &t,
                &RationalPoint::new(integer(1), integer(ordinate)),
            )
            .unwrap();
            assert_eq!(at(chart.variable_map(), &t, ordinate / 2), ratio(1, 1));
            assert_eq!(at(chart.root_map(), &t, ordinate / 2), ratio(ordinate, 1));
            assert_eq!(at(chart.jacobian(), &t, 0), ratio(ordinate, 1));
            assert_eq!(
                chart.pullback(chart.radicand()).unwrap(),
                chart.root_map().pow(2).unwrap()
            );
        }
        assert_eq!(
            QuadraticRationalization::from_point(
                &q,
                &x,
                &t,
                &RationalPoint::new(integer(1), integer(0))
            ),
            Err(RationalizationError::PointOffCover)
        );
    }

    #[test]
    fn discovery_uses_branch_point_expanded_square_or_infinity() {
        let (x, t) = (Symbol::new("x"), Symbol::new("t"));
        let zero = QuadraticRationalization::discover(&radicand(&x, 2, 3, 0), &x, &t).unwrap();
        assert_eq!(at(zero.variable_map(), &t, 2), ratio(3, 2));
        assert_eq!(at(zero.root_map(), &t, 2), ratio(3, 1));

        let q = polynomial(Expr::add([
            Expr::mul([Expr::integer(2), Expr::pow(Expr::symbol("x"), 2).unwrap()]),
            Expr::symbol("x"),
            Expr::pow(Expr::add([Expr::symbol("m"), Expr::integer(-1)]), 2).unwrap(),
        ]));
        let symbolic = QuadraticRationalization::discover(&q, &x, &t).unwrap();
        let values = HashMap::from([(t.clone(), ratio(0, 1)), (Symbol::new("m"), ratio(3, 1))]);
        assert_eq!(
            symbolic.variable_map().evaluate(&values).unwrap(),
            ratio(-1, 2)
        );
        assert_eq!(symbolic.root_map().evaluate(&values).unwrap(), ratio(2, 1));

        let infinity = QuadraticRationalization::discover(&radicand(&x, 1, 0, 2), &x, &t).unwrap();
        assert_eq!(at(infinity.variable_map(), &t, 1), ratio(1, 2));
        assert_eq!(at(infinity.root_map(), &t, 1), ratio(3, 2));
        assert_eq!(at(infinity.jacobian(), &t, 1), ratio(-3, 2));
    }

    #[test]
    fn threshold_uses_a_rational_branch_point() {
        let (x, t, m) = (Symbol::new("x"), Symbol::new("t"), Symbol::new("m"));
        let first = RationalFunction::variable(m.clone())
            .add(&integer(1))
            .unwrap()
            .reciprocal()
            .unwrap();
        let chart = QuadraticRationalization::threshold(&x, &t, &first, &integer(2)).unwrap();
        let values = HashMap::from([(t.clone(), ratio(2, 1)), (m, ratio(1, 1))]);
        assert_eq!(
            chart.variable_map().evaluate(&values).unwrap(),
            ratio(5, 16)
        );
        assert_eq!(chart.root_map().evaluate(&values).unwrap(), ratio(-9, 16));
        assert_eq!(chart.jacobian().evaluate(&values).unwrap(), ratio(-9, 32));
        assert_eq!(
            chart.pullback(chart.radicand()).unwrap(),
            chart.root_map().pow(2).unwrap()
        );
        assert_eq!(
            QuadraticRationalization::threshold(&x, &t, &first, &first),
            Err(RationalizationError::SingularQuadratic)
        );
    }

    #[test]
    fn positive_half_line_requires_scoped_sign_conditions() {
        let (x, t) = (Symbol::new("x"), Symbol::new("t"));
        let ordinary =
            QuadraticRationalization::positive_half_line(&radicand(&x, 1, -1, 1), &x, &t)
                .unwrap()
                .unwrap();
        assert_eq!(at(ordinary.variable_map(), &t, 0), ratio(0, 1));
        assert_eq!(at(ordinary.root_map(), &t, 0), ratio(1, 1));
        assert_eq!(at(ordinary.variable_map(), &t, 1), ratio(8, 5));
        assert_eq!(at(ordinary.root_map(), &t, 1), ratio(7, 5));
        assert_eq!(at(ordinary.jacobian(), &t, 1), ratio(28, 25));
        let threshold =
            QuadraticRationalization::positive_half_line(&radicand(&x, 4, 6, 0), &x, &t)
                .unwrap()
                .unwrap();
        assert_eq!(at(threshold.variable_map(), &t, 0), ratio(0, 1));
        assert_eq!(at(threshold.root_map(), &t, 0), ratio(0, 1));
        assert_eq!(at(threshold.variable_map(), &t, 1), ratio(6, 5));
        assert_eq!(at(threshold.root_map(), &t, 1), ratio(18, 5));
        assert_eq!(at(threshold.jacobian(), &t, 1), ratio(36, 25));
        for (a, b, c) in [
            (1, -2, 1),
            (1, -3, 1),
            (1, 0, 0),
            (1, -1, 0),
            (2, 1, 1),
            (1, 1, 2),
        ] {
            assert_eq!(
                QuadraticRationalization::positive_half_line(&radicand(&x, a, b, c), &x, &t),
                Ok(None)
            );
        }
    }

    #[test]
    fn discriminant_and_contour_probe_leave_other_degrees_unresolved() {
        let (x, y, t) = (Symbol::new("x"), Symbol::new("y"), Symbol::new("t"));
        let source = polynomial(Expr::add([
            Expr::pow(Expr::symbol("x"), 2).unwrap(),
            Expr::mul([Expr::symbol("x"), Expr::symbol("y")]),
            Expr::integer(-2),
        ]));
        let discriminant = quadratic_discriminant(&source, &x).unwrap().unwrap();
        assert_eq!(discriminant, radicand(&y, 1, 0, 8));
        assert_eq!(quadratic_discriminant(&source, &y), Ok(None));
        assert_eq!(
            QuadraticRationalization::positive_half_line(&source, &y, &t),
            Ok(None)
        );
        let cubic = polynomial(Expr::pow(Expr::symbol("x"), 3).unwrap());
        assert_eq!(quadratic_discriminant(&cubic, &x), Ok(None));
        assert_eq!(
            QuadraticRationalization::positive_half_line(&cubic, &x, &t),
            Ok(None)
        );
    }

    #[test]
    fn exhausted_square_test_is_not_a_proof_of_no_point() {
        let (x, t) = (Symbol::new("x"), Symbol::new("t"));
        let source = polynomial(Expr::add([
            Expr::mul([Expr::integer(2), Expr::pow(Expr::symbol("x"), 2).unwrap()]),
            Expr::symbol("x"),
            Expr::pow(Expr::symbol("w"), 100).unwrap(),
            Expr::integer(1),
        ]));
        assert!(matches!(
            QuadraticRationalization::discover(&source, &x, &t),
            Err(RationalizationError::SquareTestLimit(_))
        ));
    }

    #[test]
    fn untrusted_polynomials_and_colliding_parameters_fail_closed() {
        let (x, t) = (Symbol::new("x"), Symbol::new("t"));
        let q = radicand(&x, 1, 0, 2);
        let malformed = Polynomial {
            variables: vec![x.clone()],
            terms: BTreeMap::from([(Monomial(Box::new([])), ratio(1, 1))]),
        };
        assert_eq!(
            QuadraticRationalization::discover(&malformed, &x, &t),
            Err(RationalizationError::MalformedPolynomial)
        );
        assert_eq!(
            QuadraticRationalization::discover(&q, &x, &x),
            Err(RationalizationError::ParameterCollision(x.clone()))
        );
        assert_eq!(
            QuadraticRationalization::discover(&radicand(&x, 1, 2, 1), &x, &t),
            Err(RationalizationError::SingularQuadratic)
        );
        let dependent = RationalPoint::new(
            RationalFunction::variable(x.clone()),
            RationalFunction::zero(),
        );
        assert_eq!(
            QuadraticRationalization::from_point(&q, &x, &t, &dependent),
            Err(RationalizationError::CoordinateDependsOnVariable(x.clone()))
        );
        let invalid = RationalPoint::new(
            RationalFunction::from_rational(BigRational::new_raw(1.into(), 0.into())),
            RationalFunction::zero(),
        );
        assert_eq!(
            QuadraticRationalization::from_point(&q, &x, &t, &invalid),
            Err(RationalizationError::MalformedPolynomial)
        );
        let chart = QuadraticRationalization::discover(&q, &x, &t).unwrap();
        assert_eq!(
            chart.pullback(&RationalFunction::variable(t.clone())),
            Err(RationalizationError::ParameterCollision(t))
        );
    }
}
