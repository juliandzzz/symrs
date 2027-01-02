//! Exact scalar second-order linear ODEs with rational data and elementary forcing.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::{GaussianRational, PolynomialError, RationalFunctionError, UniPolynomial};
use symrs_core::{check_cancelled, traversal::substitute_symbols};
use thiserror::Error;

use super::{HigherOrderOdeError, parse_polynomial, solve_mode, square_root};
use crate::math::DifferentiationError;
use crate::math::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::math::simplify::{BridgeError, BridgeOptions, together_expr};
use crate::{DomainCondition, Expr, ExprError, ExprView, Symbol, differentiate};

/// The leading and first-derivative coefficients in the original variable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SecondOrderOdeKind {
    /// `a y'' + b y' + c y = g(x)` on the real line.
    ConstantCoefficients,
    /// `a x² y'' + b x y' + c y = g(x)` on `x > 0`.
    CauchyEuler,
}

/// An exact summand of the right-hand side, in the original variable `x`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SecondOrderForcing {
    /// Constant-coefficient equations only; coefficients are ordered by ascending degree.
    Polynomial(Vec<BigRational>),
    /// `amplitude * exp(rate * x)` for a constant-coefficient equation.
    Exponential {
        rate: BigRational,
        amplitude: BigRational,
    },
    /// `cosine * cos(frequency * x) + sine * sin(frequency * x)` for a
    /// constant-coefficient equation.
    Harmonic {
        frequency: BigRational,
        cosine: BigRational,
        sine: BigRational,
    },
    /// `amplitude * x^exponent` for a Cauchy–Euler equation.
    EulerPower {
        exponent: BigRational,
        amplitude: BigRational,
    },
}

/// Exact rational data for an equation-first second-order problem.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SecondOrderConditions {
    /// An unconstrained general solution.
    General,
    /// The point, value and first derivative at a single point.
    Initial {
        point: BigRational,
        value: BigRational,
        derivative: BigRational,
    },
    /// Two (point, value) pairs. The points must be distinct.
    Dirichlet([(BigRational, BigRational); 2]),
}

/// A supported, nondegenerate second-order ODE with an explicit forcing sum.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SecondOrderOde {
    independent: Symbol,
    kind: SecondOrderOdeKind,
    operator: Operator,
    forcing: Vec<Mode>,
}

impl SecondOrderOde {
    /// Constructs the equation in the selected form. Empty forcing is homogeneous.
    ///
    /// # Errors
    /// Rejects a zero leading coefficient, invalid rationals or incompatible forcing.
    pub fn new(
        independent: Symbol,
        kind: SecondOrderOdeKind,
        a: BigRational,
        b: BigRational,
        c: BigRational,
        forcing: Vec<SecondOrderForcing>,
    ) -> Result<Self, SecondOrderOdeError> {
        let a = normalize_input(&a)?;
        let b = normalize_input(&b)?;
        let c = normalize_input(&c)?;
        if a.is_zero() {
            return Err(SecondOrderOdeError::ZeroLeadingCoefficient);
        }
        let forcing = forcing
            .into_iter()
            .map(|term| Mode::from_forcing(kind, term))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            independent,
            kind,
            operator: Operator { a, b, c },
            forcing,
        })
    }

    fn time(&self, x: Expr) -> Expr {
        match self.kind {
            SecondOrderOdeKind::ConstantCoefficients => x,
            SecondOrderOdeKind::CauchyEuler => match x.as_rational() {
                Some(q) if q.is_one() => Expr::integer(0),
                Some(_) => Expr::apply("log", [x]),
                None => Expr::apply("log", [x.clone()]).with_domain_condition(positive(x)),
            },
        }
    }

    fn coordinate(&self) -> Expr {
        self.time(Expr::symbol(self.independent.name()))
    }

    fn integration_constants(
        &self,
        [first, second]: [&Symbol; 2],
    ) -> Result<[Expr; 2], SecondOrderOdeError> {
        if first == second || first == &self.independent || second == &self.independent {
            return Err(SecondOrderOdeError::CollidingSymbols);
        }
        Ok([first, second].map(|symbol| Expr::symbol(symbol.name())))
    }

    fn initial_coordinate(
        &self,
        point: &BigRational,
    ) -> Result<(Expr, BigRational), SecondOrderOdeError> {
        let dt_dx = match self.kind {
            SecondOrderOdeKind::ConstantCoefficients => BigRational::one(),
            SecondOrderOdeKind::CauchyEuler if point.is_positive() => point.recip(),
            SecondOrderOdeKind::CauchyEuler => {
                return Err(SecondOrderOdeError::InitialPointOutsideDomain);
            }
        };
        Ok((self.time(rational(point.clone())), dt_dx))
    }

    fn parts(&self) -> Result<(HomogeneousBasis, Vec<Mode>), SecondOrderOdeError> {
        check_cancelled()?;
        let Operator { a, b, c } = &self.operator;
        // For t = log(x), x² y'' = Y''(t) − Y'(t) and x y' = Y'(t).
        let linear = match self.kind {
            SecondOrderOdeKind::ConstantCoefficients => b.clone(),
            SecondOrderOdeKind::CauchyEuler => b - a,
        };
        let center = -&linear / (a + a);
        let gap_squared = &center * &center - c / a;
        let operator = [c.clone(), linear, a.clone()];
        let mut particular = Vec::with_capacity(self.forcing.len());
        for term in &self.forcing {
            let coefficients = solve_mode(&operator, &term.rate, &term.coefficients)?;
            particular.push(Mode {
                rate: term.rate.clone(),
                coefficients,
            });
        }
        Ok((
            HomogeneousBasis {
                center,
                gap_squared,
            },
            particular,
        ))
    }

    // Replay the rendered result in x, independently of the triangular solve and jet fit.
    fn verify(
        &self,
        expression: Expr,
        data: SecondOrderConditions,
    ) -> Result<SecondOrderOdeSolution, SecondOrderOdeError> {
        check_cancelled()?;
        let Operator { a, b, c } = &self.operator;
        let x = Expr::symbol(self.independent.name());
        let (leading, linear, expression) = match self.kind {
            SecondOrderOdeKind::ConstantCoefficients => {
                (rational(a.clone()), rational(b.clone()), expression)
            }
            SecondOrderOdeKind::CauchyEuler => (
                rational(a.clone()) * &x * &x,
                rational(b.clone()) * &x,
                expression.with_domain_condition(positive(x)),
            ),
        };
        let first = differentiate(&expression, &self.independent).map_err(verification_error)?;
        let second = differentiate(&first, &self.independent).map_err(verification_error)?;
        let forcing = sum_modes(&self.forcing, &self.coordinate());
        let residual = Expr::add([
            leading * second,
            linear * &first,
            rational(c.clone()) * &expression,
            -forcing,
        ]);
        let at = |y: &Expr, point: &BigRational, expected: BigRational| {
            let actual = substitute_symbols(
                &y.without_conditions(),
                &HashMap::from([(self.independent.clone(), rational(point.clone()))]),
                evaluate_elementary,
            )
            .map_err(expression_error)?;
            verified_zero(actual - rational(expected))
        };
        let initial_residuals = match data {
            SecondOrderConditions::General => None,
            SecondOrderConditions::Initial {
                point,
                value,
                derivative,
            } => Some([
                at(&expression, &point, value)?,
                at(&first, &point, derivative)?,
            ]),
            SecondOrderConditions::Dirichlet([(x0, y0), (x1, y1)]) => {
                Some([at(&expression, &x0, y0)?, at(&expression, &x1, y1)?])
            }
        };
        SecondOrderOdeSolution::certified(expression, residual, initial_residuals)
    }
}

/// A solution with an exactly verified residual on its recorded domain.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SecondOrderOdeSolution {
    expression: Expr,
    residual: Expr,
    initial_residuals: Option<[Expr; 2]>,
}

impl SecondOrderOdeSolution {
    fn certified(
        expression: Expr,
        residual: Expr,
        initial_residuals: Option<[Expr; 2]>,
    ) -> Result<Self, SecondOrderOdeError> {
        let residual = verified_zero(residual)?
            .with_conditions(expression.domain_conditions().iter().cloned());
        Ok(Self {
            expression,
            residual,
            initial_residuals,
        })
    }

    /// The exact real expression, including its domain conditions.
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    /// The residual of the original equation: exact zero with the solution's domain conditions.
    pub fn verification_residual(&self) -> &Expr {
        &self.residual
    }

    /// Exact residuals in the supplied initial jet or two Dirichlet values.
    pub fn initial_residuals(&self) -> Option<&[Expr; 2]> {
        self.initial_residuals.as_ref()
    }
}

/// Why an exact second-order solution could not be returned.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum SecondOrderOdeError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("the leading coefficient must be nonzero")]
    ZeroLeadingCoefficient,
    #[error("a rational input has zero denominator")]
    InvalidRational,
    #[error("the forcing family is incompatible with the equation form")]
    UnsupportedForcing,
    #[error("the initial point of a Cauchy–Euler problem must be positive")]
    InitialPointOutsideDomain,
    #[error("integration constants must be distinct and different from the independent variable")]
    CollidingSymbols,
    #[error("the exact ODE computation exceeds the available polynomial workspace")]
    ResourceLimit,
    #[error("second-order equation is outside the supported coefficient or condition families")]
    UnsupportedEquation,
    #[error("the two Dirichlet points must be distinct")]
    CoincidentBoundaryPoints,
    #[error("the Dirichlet system has no certified unique solution")]
    UncertifiedBoundarySystem,
    #[error("the exact ODE or initial-condition residual did not vanish")]
    VerificationFailed,
}

/// Solves an equation with two arbitrary real integration constants.
///
/// # Errors
/// Returns an error if the symbols collide or exact verification fails.
pub fn solve_second_order_ode(
    ode: &SecondOrderOde,
    constants: [&Symbol; 2],
) -> Result<SecondOrderOdeSolution, SecondOrderOdeError> {
    let constants = ode.integration_constants(constants)?;
    let time = ode.coordinate();
    let (basis, modes) = ode.parts()?;
    let solution = Expr::add([sum_modes(&modes, &time), basis.render(&time, constants)]);
    ode.verify(solution, SecondOrderConditions::General)
}

/// Solves an IVP with exact rational `y(point) = value` and `y'(point) = derivative`.
///
/// # Errors
/// Rejects invalid rational initial data, invalid points for the equation
/// domain, and any unverified residual.
pub fn solve_second_order_ode_ivp(
    ode: &SecondOrderOde,
    point: &BigRational,
    value: &BigRational,
    derivative: &BigRational,
) -> Result<SecondOrderOdeSolution, SecondOrderOdeError> {
    let point = normalize_input(point)?;
    let (origin, dt_dx) = ode.initial_coordinate(&point)?;
    let value = normalize_input(value)?;
    let derivative = normalize_input(derivative)?;
    let (basis, modes) = ode.parts()?;
    let particular_jet = [
        sum_modes(&modes, &origin),
        Expr::add(modes.iter().map(|mode| mode.derivative_at(&origin))),
    ];
    let constants = basis.fit_initial_jet(particular_jet, &value, &derivative, &dt_dx);
    let time = ode.coordinate();
    let centered_time = Expr::add([time.clone(), scale_sum(-BigRational::one(), &origin)]);
    let expression = Expr::add([
        sum_modes(&modes, &time),
        basis.render(&centered_time, constants),
    ]);
    ode.verify(
        expression,
        SecondOrderConditions::Initial {
            point,
            value,
            derivative,
        },
    )
}

/// Solves an equation given by `[c(x), b(x), a(x)]` and the right-hand side.
///
/// Supports constant and Cauchy–Euler operators with rational polynomial forcing,
/// plus homogeneous integer-order Bessel equations on the positive half-line.
/// Dirichlet data require an exactly rational, nonzero boundary determinant in
/// the centered fundamental basis. Bessel equations accept no extra conditions.
pub fn solve_second_order_equation(
    coefficients: &[Expr; 3],
    forcing: &Expr,
    independent: Symbol,
    data: SecondOrderConditions,
    constants: [&Symbol; 2],
) -> Result<SecondOrderOdeSolution, SecondOrderOdeError> {
    let [c, b, a] = coefficients
        .each_ref()
        .map(|p| parse_polynomial(p, &independent));
    let (c, b, a) = (c?, b?, a?);
    let rhs = parse_polynomial(forcing, &independent)?;
    let (kind, a, b, c) = if let (Some(a), Some(b), Some(c)) = (
        monomial_coefficient(&a, 0),
        monomial_coefficient(&b, 0),
        monomial_coefficient(&c, 0),
    ) {
        (SecondOrderOdeKind::ConstantCoefficients, a, b, c)
    } else if let (Some(a), Some(b)) = (monomial_coefficient(&a, 2), monomial_coefficient(&b, 1)) {
        if a.is_zero() {
            return Err(SecondOrderOdeError::ZeroLeadingCoefficient);
        }
        if let Some(c) = monomial_coefficient(&c, 0) {
            (SecondOrderOdeKind::CauchyEuler, a, b, c)
        } else if a == b && rhs.is_zero() && data == SecondOrderConditions::General {
            return solve_bessel_equation(&independent, &a, &c, constants);
        } else {
            return Err(SecondOrderOdeError::UnsupportedEquation);
        }
    } else {
        return Err(SecondOrderOdeError::UnsupportedEquation);
    };
    let terms = match (kind, rhs.degree()) {
        (_, None) => Vec::new(),
        (SecondOrderOdeKind::ConstantCoefficients, Some(_)) => {
            vec![SecondOrderForcing::Polynomial(rhs.coefficients().to_vec())]
        }
        (SecondOrderOdeKind::CauchyEuler, Some(degree)) => (0..=degree)
            .filter_map(|k| {
                let amplitude = rhs.coefficient(k);
                (!amplitude.is_zero()).then(|| SecondOrderForcing::EulerPower {
                    exponent: BigRational::from_integer(k.into()),
                    amplitude,
                })
            })
            .collect(),
    };
    let ode = SecondOrderOde::new(independent, kind, a, b, c, terms)?;
    match data {
        SecondOrderConditions::General => solve_second_order_ode(&ode, constants),
        SecondOrderConditions::Initial {
            point,
            value,
            derivative,
        } => solve_second_order_ode_ivp(&ode, &point, &value, &derivative),
        SecondOrderConditions::Dirichlet(points) => solve_dirichlet(&ode, points),
    }
}

impl From<HigherOrderOdeError> for SecondOrderOdeError {
    fn from(error: HigherOrderOdeError) -> Self {
        match error {
            HigherOrderOdeError::Cancelled(e) => e.into(),
            HigherOrderOdeError::ResourceLimit(_) => Self::ResourceLimit,
            HigherOrderOdeError::VerificationFailed => Self::VerificationFailed,
            _ => Self::UnsupportedEquation,
        }
    }
}

fn verified_zero(residual: Expr) -> Result<Expr, SecondOrderOdeError> {
    check_cancelled()?;
    // Generated denominators are nonzero constants or x on the positive Euler chart.
    // Derivative guards such as x != 0 are redundant there; restore the source domain once.
    let expanded = symrs_core::expand(&residual.without_conditions()).map_err(expression_error)?;
    if expanded.is_zero() {
        return Ok(expanded.without_conditions());
    }
    let options = BridgeOptions {
        quadratic_radicals: true,
        preserve_conditions: false,
        ..BridgeOptions::default()
    };
    let reduced = together_expr(&expanded, options).map_err(|error| match error {
        BridgeError::Cancelled(e) => e.into(),
        BridgeError::Expression(e) => expression_error(e),
        BridgeError::Rational(RationalFunctionError::Polynomial(PolynomialError::Cancelled(e))) => {
            e.into()
        }
        _ => SecondOrderOdeError::VerificationFailed,
    })?;
    if !reduced.is_zero() {
        return Err(SecondOrderOdeError::VerificationFailed);
    }
    Ok(reduced)
}

fn expression_error(error: ExprError) -> SecondOrderOdeError {
    match error {
        ExprError::Cancelled(e) => e.into(),
        _ => SecondOrderOdeError::VerificationFailed,
    }
}

fn verification_error(error: DifferentiationError) -> SecondOrderOdeError {
    match error {
        DifferentiationError::Expression(e) => expression_error(e),
        _ => SecondOrderOdeError::VerificationFailed,
    }
}

fn evaluate_elementary(name: &str, args: Vec<Expr>) -> Result<Expr, ExprError> {
    check_cancelled().map_err(ExprError::Cancelled)?;
    match (name, args.as_slice()) {
        ("log", [q]) if q.as_rational().is_some_and(One::is_one) => Ok(Expr::integer(0)),
        ("sin", [q]) if q.is_zero() => Ok(Expr::integer(0)),
        ("cos" | "exp", [q]) if q.is_zero() => Ok(Expr::integer(1)),
        _ => Ok(Expr::apply(name, args)),
    }
}

fn monomial_coefficient(poly: &UniPolynomial, exponent: usize) -> Option<BigRational> {
    (poly.degree() <= Some(exponent) && (0..exponent).all(|k| poly.coefficient(k).is_zero()))
        .then(|| poly.coefficient(exponent))
}

fn solve_bessel_equation(
    independent: &Symbol,
    a: &BigRational,
    c: &UniPolynomial,
    [first, second]: [&Symbol; 2],
) -> Result<SecondOrderOdeSolution, SecondOrderOdeError> {
    let k_squared = c.coefficient(2) / a;
    let order_squared = -c.coefficient(0) / a;
    if c.degree() != Some(2)
        || !c.coefficient(1).is_zero()
        || !k_squared.is_positive()
        || order_squared.is_negative()
        || !order_squared.is_integer()
    {
        return Err(SecondOrderOdeError::UnsupportedEquation);
    }
    let root = order_squared.numer().sqrt();
    if &root * &root != *order_squared.numer() {
        return Err(SecondOrderOdeError::UnsupportedEquation);
    }
    if first == second || first == independent || second == independent {
        return Err(SecondOrderOdeError::CollidingSymbols);
    }
    check_cancelled()?;
    let x = Expr::symbol(independent.name());
    let z = square_root(k_squared) * &x;
    let n = Expr::integer(root);
    let next = &n + 1;
    // The Wronskian of J_n(z), Y_n(z) is 2/(pi*z) on z>0. Keep the order
    // exact: the adjacent-order identities require neither an i32 nor n steps.
    let basis = |order: &Expr| {
        let j = Expr::apply("BesselJ", [order.clone(), z.clone()]);
        let y = Expr::apply("BesselY", [order.clone(), z.clone()]);
        Expr::symbol(first.name()) * j + Expr::symbol(second.name()) * y
    };
    let value = basis(&n);
    let adjacent = basis(&next);
    // θ = x D_x = z D_z. Apply θ twice using the two first-order recurrences,
    // independently of the recognition of c(x) as a quadratic.
    let theta = &n * &value - &z * &adjacent;
    let theta_next = &z * &value - &next * &adjacent;
    let theta_squared = &n * theta - &z * (adjacent + theta_next);
    let residual =
        rational(a.clone()) * theta_squared + c.to_polynomial(independent).to_expr() * &value;
    SecondOrderOdeSolution::certified(value.with_domain_condition(positive(z)), residual, None)
}

fn solve_dirichlet(
    ode: &SecondOrderOde,
    [(x0, y0), (x1, y1)]: [(BigRational, BigRational); 2],
) -> Result<SecondOrderOdeSolution, SecondOrderOdeError> {
    let x0 = normalize_input(&x0)?;
    let x1 = normalize_input(&x1)?;
    if x0 == x1 {
        return Err(SecondOrderOdeError::CoincidentBoundaryPoints);
    }
    let (t0, _) = ode.initial_coordinate(&x0)?;
    let (t1, _) = ode.initial_coordinate(&x1)?;
    let y0 = normalize_input(&y0)?;
    let y1 = normalize_input(&y1)?;
    let (basis, modes) = ode.parts()?;
    let offset = scale_sum(-BigRational::one(), &t0);
    let span = Expr::add([t1.clone(), offset.clone()]);
    let zero = Expr::integer(0);
    let determinant = basis.render(&span, [zero.clone(), Expr::integer(1)]);
    let determinant = determinant
        .as_rational()
        .filter(|q| !q.is_zero())
        .ok_or(SecondOrderOdeError::UncertifiedBoundarySystem)?;
    let p0 = sum_modes(&modes, &t0);
    let first = Expr::add([rational(y0.clone()), scale_sum(-BigRational::one(), &p0)]);
    let second_offset = Expr::add([
        sum_modes(&modes, &t1),
        basis.render(&span, [first.clone(), zero]),
    ]);
    let second = scale_sum(
        determinant.recip(),
        &Expr::add([
            rational(y1.clone()),
            scale_sum(-BigRational::one(), &second_offset),
        ]),
    );
    let time = ode.coordinate();
    let expression = Expr::add([
        sum_modes(&modes, &time),
        basis.render(&Expr::add([time, offset]), [first, second]),
    ]);
    ode.verify(
        expression,
        SecondOrderConditions::Dirichlet([(x0, y0), (x1, y1)]),
    )
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Operator {
    a: BigRational,
    b: BigRational,
    c: BigRational,
}

// Re(e^(rate*t) * sum(coefficients[j] * t^j)); Gaussian rationals encode the
// real cosine/sine pair, with the sine coefficient negated in the imaginary part.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Mode {
    rate: GaussianRational,
    coefficients: Vec<GaussianRational>,
}

impl Mode {
    fn from_forcing(
        kind: SecondOrderOdeKind,
        forcing: SecondOrderForcing,
    ) -> Result<Self, SecondOrderOdeError> {
        use SecondOrderForcing::{EulerPower, Exponential, Harmonic, Polynomial};
        use SecondOrderOdeKind::{CauchyEuler, ConstantCoefficients};
        check_cancelled()?;
        let (rate, coefficients) = match (kind, forcing) {
            (ConstantCoefficients, Polynomial(coefficients)) => (
                GaussianRational::zero(),
                coefficients
                    .iter()
                    .map(|q| normalize_input(q).map(gaussian_real))
                    .collect::<Result<_, _>>()?,
            ),
            (ConstantCoefficients, Exponential { rate, amplitude })
            | (
                CauchyEuler,
                EulerPower {
                    exponent: rate,
                    amplitude,
                },
            ) => (
                gaussian_real(normalize_input(&rate)?),
                vec![gaussian_real(normalize_input(&amplitude)?)],
            ),
            (
                ConstantCoefficients,
                Harmonic {
                    frequency,
                    cosine,
                    sine,
                },
            ) => (
                gaussian(BigRational::zero(), normalize_input(&frequency)?),
                vec![gaussian(
                    normalize_input(&cosine)?,
                    -normalize_input(&sine)?,
                )],
            ),
            _ => return Err(SecondOrderOdeError::UnsupportedForcing),
        };
        Ok(Self { rate, coefficients })
    }

    fn derivative(&self, coefficients: &[GaussianRational]) -> Vec<GaussianRational> {
        let mut derivative: Vec<_> = coefficients
            .iter()
            .map(|q| self.rate.clone() * q.clone())
            .collect();
        for (j, q) in coefficients.iter().enumerate().skip(1) {
            derivative[j - 1] =
                derivative[j - 1].clone() + GaussianRational::from_integer(j) * q.clone();
        }
        derivative
    }

    fn value_at(&self, t: &Expr) -> Expr {
        self.render(t, &self.coefficients)
    }

    fn derivative_at(&self, t: &Expr) -> Expr {
        self.render(t, &self.derivative(&self.coefficients))
    }

    fn render(&self, t: &Expr, coefficients: &[GaussianRational]) -> Expr {
        let re = polynomial(t, coefficients.iter().map(GaussianRational::real_part));
        let im = polynomial(t, coefficients.iter().map(GaussianRational::imaginary_part));
        let angle = Expr::mul([rational(self.rate.imaginary_part().clone()), t.clone()]);
        let oscillation = Expr::add([
            Expr::mul([re, elementary("cos", angle.clone(), 1)]),
            Expr::mul([Expr::integer(-1), im, elementary("sin", angle, 0)]),
        ]);
        Expr::mul([
            exponential(t, rational(self.rate.real_part().clone())),
            oscillation,
        ])
    }
}

struct HomogeneousBasis {
    center: BigRational,
    gap_squared: BigRational,
}

impl HomogeneousBasis {
    fn fit_initial_jet(
        &self,
        [p0, p1]: [Expr; 2],
        value: &BigRational,
        derivative: &BigRational,
        dt_dx: &BigRational,
    ) -> [Expr; 2] {
        let first = Expr::add([rational(value.clone()), scale_sum(-BigRational::one(), &p0)]);
        let first_derivative = scale_sum(self.center.clone(), &first);
        let second = Expr::add([
            rational(derivative / dt_dx),
            scale_sum(-BigRational::one(), &p1),
            scale_sum(-BigRational::one(), &first_derivative),
        ]);
        [first, second]
    }

    fn render(&self, t: &Expr, [first, second]: [Expr; 2]) -> Expr {
        let center = rational(self.center.clone());
        let magnitude = self.gap_squared.abs();
        if magnitude.is_zero() {
            return Expr::mul([
                exponential(t, center),
                Expr::add([first, Expr::mul([second, t.clone()])]),
            ]);
        }
        let radicand = rational(magnitude.clone());
        let exact_root = Expr::pow_rational(radicand.clone(), BigRational::new(1.into(), 2.into()))
            .expect("a positive rational has a real square root");
        // The numeric evaluator supports the named real sqrt, not an irreducible RationalPow.
        let gap = if exact_root.as_rational().is_some() {
            exact_root
        } else {
            Expr::apply("sqrt", [radicand])
        };
        // 1/gap = gap/|gap²|, without a new symbolic nonzero condition.
        let scaled_second = Expr::mul([rational(magnitude.recip()), gap.clone(), second]);
        if self.gap_squared.is_positive() {
            let plus = Expr::add([center.clone(), gap.clone()]);
            let minus = Expr::add([center, Expr::mul([Expr::integer(-1), gap])]);
            Expr::mul([
                rational(BigRational::new(1.into(), 2.into())),
                Expr::add([
                    Expr::mul([
                        exponential(t, plus),
                        Expr::add([first.clone(), scaled_second.clone()]),
                    ]),
                    Expr::mul([
                        exponential(t, minus),
                        Expr::add([first, Expr::mul([Expr::integer(-1), scaled_second])]),
                    ]),
                ]),
            ])
        } else {
            let angle = Expr::mul([gap, t.clone()]);
            Expr::mul([
                exponential(t, center),
                Expr::add([
                    Expr::mul([first, elementary("cos", angle.clone(), 1)]),
                    Expr::mul([scaled_second, elementary("sin", angle, 0)]),
                ]),
            ])
        }
    }
}

fn normalize_input(q: &BigRational) -> Result<BigRational, SecondOrderOdeError> {
    check_cancelled()?;
    if q.denom().is_zero() {
        return Err(SecondOrderOdeError::InvalidRational);
    }
    Ok(BigRational::new(q.numer().clone(), q.denom().clone()))
}

fn gaussian(real: BigRational, imaginary: BigRational) -> GaussianRational {
    GaussianRational::new(real, imaginary).expect("internally normalized rational components")
}

fn gaussian_real(real: BigRational) -> GaussianRational {
    gaussian(real, BigRational::zero())
}

fn rational(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}

fn positive(x: Expr) -> DomainCondition {
    DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [x])
}

fn scale_sum(value: BigRational, sum: &Expr) -> Expr {
    let factor = rational(value);
    match sum.view() {
        ExprView::Add(terms) => Expr::add(
            terms
                .iter()
                .map(|term| Expr::mul([factor.clone(), term.clone()])),
        )
        .with_conditions(sum.domain_conditions().iter().cloned()),
        _ => Expr::mul([factor, sum.clone()]),
    }
}

fn elementary(name: &str, argument: Expr, at_zero: i32) -> Expr {
    if argument.as_rational().is_some_and(Zero::is_zero) {
        Expr::integer(at_zero).with_conditions(argument.domain_conditions().iter().cloned())
    } else {
        Expr::apply(name, [argument])
    }
}

fn exponential(t: &Expr, rate: Expr) -> Expr {
    elementary("exp", Expr::mul([rate, t.clone()]), 1)
}

fn sum_modes(modes: &[Mode], t: &Expr) -> Expr {
    Expr::add(modes.iter().map(|mode| mode.value_at(t)))
}

fn polynomial<'a>(t: &Expr, coefficients: impl Iterator<Item = &'a BigRational>) -> Expr {
    Expr::add(
        coefficients
            .enumerate()
            .filter(|(_, q)| !q.is_zero())
            .map(|(degree, q)| {
                if degree == 0 {
                    rational(q.clone())
                } else {
                    Expr::mul([
                        rational(q.clone()),
                        Expr::pow(t.clone(), degree).expect("positive integer power"),
                    ])
                }
            }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{bessel_j, bessel_y};

    fn solve(
        coefficients: &[Expr; 3],
        forcing: &Expr,
        data: SecondOrderConditions,
    ) -> Result<SecondOrderOdeSolution, SecondOrderOdeError> {
        solve_second_order_equation(
            coefficients,
            forcing,
            Symbol::new("x"),
            data,
            [&Symbol::new("C1"), &Symbol::new("C2")],
        )
    }

    #[test]
    fn recognizes_scaled_integer_bessel_and_retains_positive_domain() {
        let x = Expr::symbol("x");
        let x2 = Expr::pow(x.clone(), 2).unwrap();
        for (c, argument, order) in [
            (x2.clone(), x.clone(), 0),
            (
                Expr::add([Expr::mul([Expr::integer(4), x2.clone()]), Expr::integer(-9)]),
                Expr::mul([Expr::integer(2), x.clone()]),
                3,
            ),
        ] {
            let solution = solve(
                &[c, x.clone(), x2.clone()],
                &Expr::integer(0),
                SecondOrderConditions::General,
            )
            .unwrap();
            let expected = Expr::add([
                Expr::mul([
                    Expr::symbol("C1"),
                    bessel_j(order, argument.clone()).unwrap(),
                ]),
                Expr::mul([
                    Expr::symbol("C2"),
                    bessel_y(order, argument.clone()).unwrap(),
                ]),
            ]);
            assert_eq!(solution.expression(), &expected);
            assert_eq!(
                solution.expression().domain_conditions(),
                &[positive(argument)]
            );
        }
    }

    #[test]
    fn detects_euler_resonance_from_expression_forcing() {
        let x = Expr::symbol("x");
        let x2 = Expr::pow(x.clone(), 2).unwrap();
        let solution = solve(
            &[Expr::integer(-2), Expr::integer(0), x2.clone()],
            &x2,
            SecondOrderConditions::General,
        )
        .unwrap();
        let reference = SecondOrderOde::new(
            Symbol::new("x"),
            SecondOrderOdeKind::CauchyEuler,
            BigRational::one(),
            BigRational::zero(),
            BigRational::from_integer((-2).into()),
            vec![SecondOrderForcing::EulerPower {
                exponent: BigRational::from_integer(2.into()),
                amplitude: BigRational::one(),
            }],
        )
        .unwrap();
        assert_eq!(
            solution,
            solve_second_order_ode(&reference, [&Symbol::new("C1"), &Symbol::new("C2")]).unwrap()
        );
        assert!(solution.verification_residual().is_zero());
        assert_eq!(solution.expression().domain_conditions(), &[positive(x)]);
    }

    #[test]
    fn fits_forced_ivp_and_two_point_dirichlet_data() {
        let x = Expr::symbol("x");
        let ivp = solve(
            &[1, 0, 1].map(Expr::integer),
            &Expr::integer(1),
            SecondOrderConditions::Initial {
                point: BigRational::zero(),
                value: BigRational::zero(),
                derivative: BigRational::zero(),
            },
        )
        .unwrap();
        let expected = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), Expr::apply("cos", [x.clone()])]),
        ]);
        assert_eq!(ivp.expression(), &expected);
        let y0 = (BigRational::zero(), BigRational::zero());
        let y1 = (BigRational::one(), BigRational::one());
        let dirichlet = [0, 0, 1].map(Expr::integer);
        let solution = solve(
            &dirichlet,
            &Expr::integer(0),
            SecondOrderConditions::Dirichlet([y0.clone(), y1]),
        )
        .unwrap();
        assert_eq!(solution.expression(), &x);
        assert_eq!(
            solve(
                &dirichlet,
                &Expr::integer(0),
                SecondOrderConditions::Dirichlet([y0.clone(), y0])
            ),
            Err(SecondOrderOdeError::CoincidentBoundaryPoints)
        );
        for solution in [ivp, solution] {
            assert!(solution.verification_residual().is_zero());
            assert!(
                solution
                    .initial_residuals()
                    .unwrap()
                    .iter()
                    .all(Expr::is_zero)
            );
        }
    }

    #[test]
    fn replay_rejects_bad_equations_and_bad_data_separately() {
        let ode = SecondOrderOde::new(
            Symbol::new("x"),
            SecondOrderOdeKind::ConstantCoefficients,
            BigRational::one(),
            BigRational::zero(),
            BigRational::zero(),
            Vec::new(),
        )
        .unwrap();
        let x = Expr::symbol("x");
        let initial = SecondOrderConditions::Initial {
            point: BigRational::zero(),
            value: BigRational::zero(),
            derivative: BigRational::one(),
        };
        // The extra x² preserves the initial jet but not the equation.
        assert_eq!(
            ode.verify(&x + &x * &x, initial.clone()),
            Err(SecondOrderOdeError::VerificationFailed)
        );
        assert_eq!(
            ode.verify(&x * 2, initial),
            Err(SecondOrderOdeError::VerificationFailed)
        );
        assert_eq!(
            ode.verify(
                &x + 1,
                SecondOrderConditions::Dirichlet([
                    (BigRational::zero(), BigRational::zero()),
                    (BigRational::one(), BigRational::one()),
                ])
            ),
            Err(SecondOrderOdeError::VerificationFailed)
        );
    }

    #[test]
    fn replay_handles_irrational_modes_and_shifted_euler_data() {
        let int = |n: i32| BigRational::from_integer(n.into());
        for (kind, coefficients, forcing, point) in [
            (
                SecondOrderOdeKind::ConstantCoefficients,
                [1, 0, -2],
                vec![],
                0,
            ),
            (
                SecondOrderOdeKind::ConstantCoefficients,
                [2, 3, 5],
                vec![
                    SecondOrderForcing::Polynomial(vec![int(5), int(2), int(3)]),
                    SecondOrderForcing::Exponential {
                        rate: int(-1),
                        amplitude: int(4),
                    },
                    SecondOrderForcing::Harmonic {
                        frequency: int(-2),
                        cosine: int(6),
                        sine: int(-7),
                    },
                ],
                1,
            ),
            (SecondOrderOdeKind::CauchyEuler, [1, 3, 3], vec![], 3),
            (
                SecondOrderOdeKind::CauchyEuler,
                [1, -1, 1],
                vec![
                    SecondOrderForcing::EulerPower {
                        exponent: int(1),
                        amplitude: int(1),
                    },
                    SecondOrderForcing::EulerPower {
                        exponent: BigRational::new((-1).into(), 2.into()),
                        amplitude: int(-2),
                    },
                ],
                2,
            ),
        ] {
            let [a, b, c] = coefficients.map(int);
            let ode = SecondOrderOde::new(Symbol::new("x"), kind, a, b, c, forcing).unwrap();
            let result = solve_second_order_ode_ivp(&ode, &int(point), &int(-2), &int(3)).unwrap();
            assert!(result.verification_residual().is_zero());
            assert!(
                result
                    .initial_residuals()
                    .unwrap()
                    .iter()
                    .all(Expr::is_zero)
            );
        }
    }

    #[test]
    fn sparse_bessel_certificate_does_not_narrow_the_index() {
        let x = Expr::symbol("x");
        let x2 = &x * &x;
        let order = Expr::integer(num_bigint::BigInt::from(1) << 1024usize);
        let solution = solve(
            &[&x2 * 2 - &order * &order, x.clone(), x2],
            &Expr::integer(0),
            SecondOrderConditions::General,
        )
        .unwrap();
        assert!(solution.expression().subexprs().any(|e| e == &order));
        assert!(solution.verification_residual().is_zero());
        assert_eq!(
            solution.expression().domain_conditions(),
            solution.verification_residual().domain_conditions()
        );
    }

    #[test]
    fn solves_large_polynomial_and_propagates_cancellation() {
        let x = Expr::symbol("x");
        let wide = Expr::integer(num_bigint::BigInt::from(1) << 1024usize);
        for n in [129, 257, 513] {
            let rhs = &wide * Expr::pow(x.clone(), n).unwrap();
            let result = solve(
                &[Expr::integer(0), Expr::integer(0), wide.clone()],
                &rhs,
                SecondOrderConditions::General,
            )
            .unwrap();
            let first = differentiate(result.expression(), &Symbol::new("x")).unwrap();
            let second = differentiate(&first, &Symbol::new("x")).unwrap();
            assert_eq!(second * &wide, rhs);
        }
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result = symrs_core::with_cancellation(&token, || {
            solve(
                &[0, 0, 1].map(Expr::integer),
                &x,
                SecondOrderConditions::General,
            )
        });
        assert_eq!(
            result,
            Err(SecondOrderOdeError::Cancelled(
                symrs_core::Cancelled::requested()
            ))
        );
    }
}
