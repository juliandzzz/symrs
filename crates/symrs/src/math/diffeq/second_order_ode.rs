//! Exact scalar second-order linear ODEs with rational data and elementary forcing.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::GaussianRational;
use thiserror::Error;

use crate::math::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::{DomainCondition, Expr, ExprView, Symbol};

const MAX_FORCING_COEFFICIENTS: usize = 128;
const MAX_INPUT_RATIONAL_BITS: u64 = 256;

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
    /// Rejects a zero leading coefficient, invalid rationals, incompatible forcing,
    /// more than 128 forcing summands or coefficients, or input numerators or
    /// denominators larger than 256 bits.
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
        if forcing.len() > MAX_FORCING_COEFFICIENTS {
            return Err(SecondOrderOdeError::ResourceLimit);
        }
        // For t = log(x), x² y'' = Y''(t) − Y'(t) and x y' = Y'(t).
        let b = match kind {
            SecondOrderOdeKind::ConstantCoefficients => b,
            SecondOrderOdeKind::CauchyEuler => b - &a,
        };
        let mut budget = MAX_FORCING_COEFFICIENTS;
        let forcing = forcing
            .into_iter()
            .map(|term| Mode::from_forcing(kind, term, &mut budget))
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
        let point = normalize_input(point)?;
        let dt_dx = match self.kind {
            SecondOrderOdeKind::ConstantCoefficients => BigRational::one(),
            SecondOrderOdeKind::CauchyEuler if point.is_positive() => point.recip(),
            SecondOrderOdeKind::CauchyEuler => {
                return Err(SecondOrderOdeError::InitialPointOutsideDomain);
            }
        };
        Ok((self.time(rational(point)), dt_dx))
    }

    fn certified_parts(&self) -> Result<(HomogeneousBasis, Vec<Mode>), SecondOrderOdeError> {
        let basis = HomogeneousBasis::certify(&self.operator)?;
        let particular = self
            .forcing
            .iter()
            .map(|term| term.invert(&self.operator))
            .collect::<Result<_, _>>()?;
        Ok((basis, particular))
    }

    fn record_solution(
        &self,
        expression: Expr,
        initial_residuals: Option<[Expr; 2]>,
    ) -> SecondOrderOdeSolution {
        let expression = if self.kind == SecondOrderOdeKind::CauchyEuler {
            expression.with_domain_condition(positive(Expr::symbol(self.independent.name())))
        } else {
            expression
        };
        let residual =
            Expr::integer(0).with_conditions(expression.domain_conditions().iter().cloned());
        SecondOrderOdeSolution {
            expression,
            residual,
            initial_residuals,
        }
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
    /// The exact real expression, including its domain conditions.
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    /// The residual of the original equation: exact zero with the solution's domain conditions.
    pub fn verification_residual(&self) -> &Expr {
        &self.residual
    }

    /// The exact value and first-derivative residuals at the specified IVP point.
    pub fn initial_residuals(&self) -> Option<&[Expr; 2]> {
        self.initial_residuals.as_ref()
    }
}

/// Why an exact second-order solution could not be returned.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum SecondOrderOdeError {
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
    #[error("the exact ODE input exceeds the forcing coefficient or rational size limit")]
    ResourceLimit,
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
    let (basis, modes) = ode.certified_parts()?;
    let solution = Expr::add([sum_modes(&modes, &time), basis.render(&time, constants)]);
    Ok(ode.record_solution(solution, None))
}

/// Solves an IVP with exact rational `y(point) = value` and `y'(point) = derivative`.
///
/// # Errors
/// Rejects invalid or oversized rational initial data, invalid points for the equation
/// domain, and any unverified residual.
pub fn solve_second_order_ode_ivp(
    ode: &SecondOrderOde,
    point: &BigRational,
    value: &BigRational,
    derivative: &BigRational,
) -> Result<SecondOrderOdeSolution, SecondOrderOdeError> {
    let (origin, dt_dx) = ode.initial_coordinate(point)?;
    let value = normalize_input(value)?;
    let derivative = normalize_input(derivative)?;
    let (basis, modes) = ode.certified_parts()?;
    let particular_jet = [
        sum_modes(&modes, &origin),
        Expr::add(modes.iter().map(|mode| mode.derivative_at(&origin))),
    ];
    let (constants, initial_residuals) =
        basis.fit_initial_jet(particular_jet, value, derivative, &dt_dx)?;
    let time = ode.coordinate();
    let centered_time = Expr::add([time.clone(), scale_sum(-BigRational::one(), &origin)]);
    let expression = Expr::add([
        sum_modes(&modes, &time),
        basis.render(&centered_time, constants),
    ]);
    Ok(ode.record_solution(expression, Some(initial_residuals)))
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
        budget: &mut usize,
    ) -> Result<Self, SecondOrderOdeError> {
        use SecondOrderForcing::{EulerPower, Exponential, Harmonic, Polynomial};
        use SecondOrderOdeKind::{CauchyEuler, ConstantCoefficients};
        let size = match &forcing {
            Polynomial(coefficients) => coefficients.len(),
            Harmonic { .. } => 2,
            Exponential { .. } | EulerPower { .. } => 1,
        };
        *budget = budget
            .checked_sub(size)
            .ok_or(SecondOrderOdeError::ResourceLimit)?;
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

    fn invert(&self, operator: &Operator) -> Result<Self, SecondOrderOdeError> {
        let [a, b, c] = [&operator.a, &operator.b, &operator.c].map(|q| gaussian_real(q.clone()));
        let shift = &self.rate;
        let weights = [
            (a.clone() * shift.clone() + b.clone()) * shift.clone() + c.clone(),
            GaussianRational::from_integer(2) * a.clone() * shift.clone() + b.clone(),
            a.clone(),
        ];
        let resonance = weights
            .iter()
            .position(|q| !q.is_zero())
            .expect("nonzero leading coefficient");
        let mut coefficients = vec![GaussianRational::zero(); self.coefficients.len() + resonance];
        // After the exponential shift, the lowest nonzero derivative order r
        // determines degree j+r from RHS degree j; lower powers are homogeneous.
        for (j, rhs) in self.coefficients.iter().enumerate().rev() {
            let mut falling = GaussianRational::one();
            let mut remaining = rhs.clone();
            let mut pivot = GaussianRational::zero();
            for (order, weight) in weights.iter().enumerate().take(coefficients.len() - j) {
                if order != 0 {
                    falling = falling * GaussianRational::from_integer(j + order);
                }
                if order == resonance {
                    pivot = weight.clone() * falling.clone();
                } else if order > resonance {
                    remaining = remaining
                        - weight.clone() * falling.clone() * coefficients[j + order].clone();
                }
            }
            coefficients[j + resonance] =
                remaining.try_div(&pivot).expect("nonzero triangular pivot");
        }
        let solved = Self {
            rate: self.rate.clone(),
            coefficients,
        };
        let first = solved.derivative(&solved.coefficients);
        let second = solved.derivative(&first);
        for (j, (p, (dp, ddp))) in solved
            .coefficients
            .iter()
            .zip(first.into_iter().zip(second))
            .enumerate()
        {
            let applied = a.clone() * ddp + b.clone() * dp + c.clone() * p.clone();
            match self.coefficients.get(j) {
                Some(rhs) if &applied == rhs => (),
                None if applied.is_zero() => (),
                _ => return Err(SecondOrderOdeError::VerificationFailed),
            }
        }
        Ok(solved)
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
    fn certify(operator: &Operator) -> Result<Self, SecondOrderOdeError> {
        let Operator { a, b, c } = operator;
        let center = -b / (a + a);
        let gap_squared = &center * &center - c / a;
        // The real centered modes have U' = gap² V, V' = U and initial
        // jets (1, 0), (0, 1). Substitution of exp(center*t) times either mode
        // gives coefficients of U and U' (or V and V') below.
        let linear = (a + a) * &center + b;
        let constant = a * (&center * &center + &gap_squared) + b * &center + c;
        if !linear.is_zero() || !constant.is_zero() {
            return Err(SecondOrderOdeError::VerificationFailed);
        }
        Ok(Self {
            center,
            gap_squared,
        })
    }

    fn fit_initial_jet(
        &self,
        [p0, p1]: [Expr; 2],
        value: BigRational,
        derivative: BigRational,
        dt_dx: &BigRational,
    ) -> Result<([Expr; 2], [Expr; 2]), SecondOrderOdeError> {
        let first = Expr::add([rational(value.clone()), scale_sum(-BigRational::one(), &p0)]);
        let first_derivative = scale_sum(self.center.clone(), &first);
        let second = Expr::add([
            rational(&derivative / dt_dx),
            scale_sum(-BigRational::one(), &p1),
            scale_sum(-BigRational::one(), &first_derivative),
        ]);
        // At t = 0 the rendered homogeneous solution has value first and
        // t-derivative first_derivative + second; convert the latter to x.
        let actual_derivative = scale_sum(
            dt_dx.clone(),
            &Expr::add([p1, first_derivative, second.clone()]),
        );
        let residuals = [
            Expr::add([p0, first.clone(), rational(-value)]),
            Expr::add([actual_derivative, rational(-derivative)]),
        ];
        if !residuals
            .iter()
            .all(|residual| residual.as_rational().is_some_and(Zero::is_zero))
        {
            return Err(SecondOrderOdeError::VerificationFailed);
        }
        Ok(([first, second], residuals))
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
    if q.denom().is_zero() {
        return Err(SecondOrderOdeError::InvalidRational);
    }
    if q.numer().bits().max(q.denom().bits()) > MAX_INPUT_RATIONAL_BITS {
        return Err(SecondOrderOdeError::ResourceLimit);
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
