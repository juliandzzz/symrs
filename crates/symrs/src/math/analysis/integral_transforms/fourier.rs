//! Fourier transforms on the real line, including supported tempered distributions.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use super::{abs, affine, constant_factor, dirac_delta, heaviside, sift_dirac_delta, unary_arg};
use crate::math::PredicateDecision;
use crate::{Assumptions, DomainCondition, ExactConstant, Expr, ExprView, Predicate, Symbol};

const MAX_ORDER: usize = isize::MAX as usize / size_of::<Expr>() - 1;
const MAX_DEPTH: usize = 64;
const PRINCIPAL_VALUE_RECIPROCAL: &str = "PrincipalValueReciprocal";

#[derive(Clone, Copy)]
enum Direction {
    Forward,
    Inverse,
}

impl Direction {
    fn sign(self) -> i32 {
        match self {
            Self::Forward => -1,
            Self::Inverse => 1,
        }
    }
}

struct Fourier<'a> {
    source: &'a Symbol,
    frequency: Expr,
    direction: Direction,
    assumptions: &'a Assumptions,
}

/// Computes `∫ f(x) exp(-2π i k x) dx` over the real line (ordinary frequency).
///
/// This is a bounded rule table, not a general integration routine. It returns
/// `None` for unsupported forms, unproved decay or affine-scale requirements,
/// input-variable restrictions not proved globally, or capture of the output
/// symbol. Parameters in real shifts, phases, and scales stand for real
/// values; variable-independent scalar multipliers may also be complex.
/// Parameter-only domain restrictions are retained.
///
/// `rect(u)` is the unit box on `|u| < 1/2` (half at either endpoint), and
/// `sinc(u)` means `sin(u)/u` with its continuous value at zero. Distribution
/// heads include `DiracDelta(u[, n])` (derivative in its argument),
/// `Heaviside(u)`, and `PrincipalValueReciprocal(u)` for the principal value
/// of `1/u`, including at its singular support. `Derivative(f, x[, n])`
/// denotes a distributional derivative in the input variable.
pub fn fourier_transform(expr: &Expr, x: &Symbol, k: &Symbol) -> Option<Expr> {
    transform(expr, x, k, Direction::Forward)
}

/// Computes `∫ F(k) exp(2π i k x) dk` over the real line, with no prefactor.
///
/// Uses the same grammar and failure conditions as [`fourier_transform`].
pub fn inverse_fourier_transform(expr: &Expr, k: &Symbol, x: &Symbol) -> Option<Expr> {
    transform(expr, k, x, Direction::Inverse)
}

fn transform(expr: &Expr, source: &Symbol, target: &Symbol, direction: Direction) -> Option<Expr> {
    if source == target || expr.contains_symbol(target) {
        return None;
    }
    let (parameters, local): (Vec<_>, Vec<_>) =
        expr.domain_conditions()
            .iter()
            .partition(|condition| match condition {
                DomainCondition::NonZero(arg) => independent(arg, source),
                DomainCondition::Predicate { args, .. } => {
                    args.iter().all(|arg| independent(arg, source))
                }
            });
    let mut assumptions = Assumptions::new();
    for condition in &parameters {
        let fact = match condition {
            DomainCondition::NonZero(arg) if real_parameter(arg) => {
                Predicate::not_equal(arg.clone(), Expr::integer(0))
            }
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (crate::math::REAL_POSITIVE_DOMAIN_PREDICATE | "real.positive", [arg])
                    if real_parameter(arg) =>
                {
                    Predicate::positive(arg.clone())
                }
                ("symrs::math::real_nonnegative" | "real.nonnegative", [arg])
                    if real_parameter(arg) =>
                {
                    Predicate::nonnegative(arg.clone())
                }
                ("real.negative", [arg]) if real_parameter(arg) => Predicate::negative(arg.clone()),
                _ => continue,
            },
            DomainCondition::NonZero(_) => continue,
        };
        assumptions.assume(fact, true).ok()?;
    }
    if local
        .iter()
        .any(|condition| assumptions.decide_domain_condition(condition) != PredicateDecision::True)
    {
        return None;
    }
    let transform = Fourier {
        source,
        frequency: Expr::symbol(target.name()),
        direction,
        assumptions: &assumptions,
    };
    Some(
        transform
            .apply(expr, MAX_DEPTH)?
            .with_conditions(parameters.into_iter().cloned()),
    )
}

impl Fourier<'_> {
    fn apply(&self, expr: &Expr, depth: usize) -> Option<Expr> {
        crate::check_cancelled().ok()?;
        let depth = depth.checked_sub(1)?;
        let (factor, rest) = constant_factor(expr, self.source);
        if !scalar_factor(&factor) {
            return None;
        }
        let (exponent, rest) = exponential_factors(&rest);
        let result = if let Some(exponent) = exponent {
            self.exponential(&exponent, &rest, depth)?
        } else if let ExprView::Add(terms) = rest.view() {
            Expr::add(
                terms
                    .iter()
                    .map(|term| self.apply(term, depth))
                    .collect::<Option<Vec<_>>>()?,
            )
        } else if let ExprView::Function { function, args } = rest.view() {
            self.function(function.name(), args, depth)?
        } else if let Some((base, power)) = negative_integer_power(&rest)
            && power <= isize::MAX as usize / size_of::<BigRational>()
        {
            self.lorentzian_power(base, power)?
        } else if let Some(result) = self.delta_product(&rest) {
            result
        } else {
            self.polynomial(&coefficients(&rest, self.source, MAX_ORDER, MAX_DEPTH)?)
        };
        Some(Expr::mul([factor, result]))
    }

    fn exponential(&self, exponent: &Expr, rest: &Expr, depth: usize) -> Option<Expr> {
        let (absolute_value, polynomial) = split_absolute_term(exponent, self.source)?;
        let [constant, linear, quadratic] = quadratic_coefficients(&polynomial, self.source)?;
        let (linear, modulation) = real_and_imaginary(&linear)?;
        let spectrum = Self {
            frequency: if is_zero(&modulation) {
                self.frequency.clone()
            } else {
                Expr::add([
                    self.frequency.clone(),
                    Expr::mul([
                        Expr::integer(self.direction.sign()),
                        modulation,
                        reciprocal(two_pi()),
                    ]),
                ])
            },
            ..*self
        };
        if let Some((coefficient, argument)) = absolute_value {
            if !is_zero(&linear) || !is_zero(&quadratic) || !is_one(rest) {
                return None;
            }
            let (slope, center) = self.affine_coordinates(argument)?;
            let decay = Expr::mul([negate(coefficient), self.magnitude(slope)]);
            if self.sign_of(&decay) != Some(Ordering::Greater) {
                return None;
            }
            let denominator = Expr::add([
                square(decay.clone()),
                Expr::mul([
                    Expr::integer(4),
                    square(pi()),
                    square(spectrum.frequency.clone()),
                ]),
            ]);
            return Some(Expr::mul([
                Expr::integer(2),
                decay,
                reciprocal(denominator),
                exp(constant),
                spectrum.phase(center),
            ]));
        }
        if is_zero(&quadratic) {
            return is_zero(&linear)
                .then(|| spectrum.apply(rest, depth))?
                .map(|value| Expr::mul([exp(constant), value]));
        }
        let decay = negate(quadratic);
        if self.sign_of(&decay) != Some(Ordering::Greater) {
            return None;
        }
        let variance = reciprocal(Expr::mul([Expr::integer(2), decay.clone()]));
        let center = Expr::mul([linear.clone(), variance.clone()]);
        let height = Expr::add([constant, Expr::mul([half(), linear, center.clone()])]);
        let gaussian = exp(negate(Expr::mul([
            reciprocal(decay.clone()),
            square(pi()),
            square(spectrum.frequency.clone()),
        ])));
        let mean = Expr::add([
            center.clone(),
            Expr::mul([spectrum.kernel_slope(), variance.clone()]),
        ]);
        let polynomial = coefficients(rest, self.source, MAX_ORDER, MAX_DEPTH)?;
        let moments = gaussian_moments(&polynomial, mean, variance)?;
        Some(Expr::mul([
            positive_sqrt(Expr::mul([pi(), reciprocal(decay)])),
            exp(height),
            spectrum.phase(center),
            gaussian,
            moments,
        ]))
    }

    fn function(&self, name: &str, args: &[Expr], depth: usize) -> Option<Expr> {
        match (name, args) {
            ("Derivative", [body, variable] | [body, variable, _])
                if variable.as_symbol() == Some(self.source) =>
            {
                let order = order(&args[2..], 1)?;
                let result = self.apply(body, depth)?;
                Some(Expr::mul([self.derivative_factor(order), result]))
            }
            ("DiracDelta", [arg] | [arg, _]) => {
                let order = order(&args[1..], 0)?;
                let (slope, center) = self.affine_coordinates(arg)?;
                let factor = if order == 0 {
                    Expr::integer(1)
                } else {
                    Expr::mul([
                        self.derivative_factor(order),
                        integer_power(reciprocal(slope.clone()), order),
                    ])
                };
                Some(Expr::mul([
                    factor,
                    reciprocal(self.magnitude(slope)),
                    self.phase(center),
                ]))
            }
            ("Heaviside", [arg]) => {
                let (slope, center) = self.affine_coordinates(arg)?;
                let orientation = match self.sign_of(&slope)? {
                    Ordering::Greater => 1,
                    Ordering::Less => -1,
                    Ordering::Equal => unreachable!("affine scale is nonzero"),
                };
                let reciprocal_distribution =
                    Expr::apply(PRINCIPAL_VALUE_RECIPROCAL, [self.frequency.clone()]);
                let step = Expr::add([
                    Expr::mul([half(), dirac_delta(self.frequency.clone())]),
                    Expr::mul([
                        Expr::integer(orientation * self.direction.sign()),
                        i(),
                        reciprocal(two_pi()),
                        reciprocal_distribution,
                    ]),
                ]);
                Some(Expr::mul([self.phase(center), step]))
            }
            (PRINCIPAL_VALUE_RECIPROCAL, [arg]) => {
                let (slope, center) = self.affine_coordinates(arg)?;
                let sign = Expr::add([
                    Expr::integer(-1),
                    Expr::mul([Expr::integer(2), heaviside(self.frequency.clone())]),
                ]);
                Some(Expr::mul([
                    Expr::integer(self.direction.sign()),
                    i(),
                    pi(),
                    reciprocal(slope),
                    self.phase(center),
                    sign,
                ]))
            }
            ("rect" | "Rect" | "sinc" | "Sinc", [arg]) => {
                let (slope, center) = self.affine_coordinates(arg)?;
                let scale = reciprocal(self.magnitude(slope));
                let argument = Expr::mul([pi(), self.frequency.clone(), scale.clone()]);
                let pair = if matches!(name, "rect" | "Rect") {
                    Expr::apply("sinc", [argument])
                } else {
                    Expr::mul([pi(), Expr::apply("rect", [argument])])
                };
                Some(Expr::mul([scale, self.phase(center), pair]))
            }
            ("sin" | "Sin" | "cos" | "Cos", [arg]) => {
                let (slope, intercept) = affine(arg, self.source)?;
                if !real_parameter(&slope) || !real_parameter(&intercept) {
                    return None;
                }
                let shift = Expr::mul([
                    Expr::integer(self.direction.sign()),
                    slope,
                    reciprocal(two_pi()),
                ]);
                let angle = Expr::mul([i(), intercept]);
                let (positive, negative) = if matches!(name, "sin" | "Sin") {
                    (negate(i()), i())
                } else {
                    (Expr::integer(1), Expr::integer(1))
                };
                Some(Expr::add([
                    Expr::mul([
                        half(),
                        positive,
                        exp(angle.clone()),
                        dirac_delta(Expr::add([self.frequency.clone(), shift.clone()])),
                    ]),
                    Expr::mul([
                        half(),
                        negative,
                        exp(negate(angle)),
                        dirac_delta(Expr::add([self.frequency.clone(), negate(shift)])),
                    ]),
                ]))
            }
            _ => None,
        }
    }

    fn lorentzian_power(&self, denominator: &Expr, power: usize) -> Option<Expr> {
        let [constant, linear, quadratic] = quadratic_coefficients(denominator, self.source)?;
        if !real_parameter(&constant) || !real_parameter(&linear) || !self.real_nonzero(&quadratic)
        {
            return None;
        }
        let inverse = reciprocal(quadratic);
        let center = Expr::mul([negate(half()), linear, inverse.clone()]);
        let width_squared = Expr::add([
            Expr::mul([constant, inverse.clone()]),
            negate(square(center.clone())),
        ]);
        if self.sign_of(&width_squared) != Some(Ordering::Greater) {
            return None;
        }
        let width = positive_sqrt(width_squared);
        let envelope_argument = Expr::mul([two_pi(), width.clone(), abs(self.frequency.clone())]);
        Some(Expr::mul([
            pi(),
            integer_power(inverse, power),
            integer_power(reciprocal(width), 2 * power - 1),
            self.phase(center),
            exp(negate(envelope_argument.clone())),
            lorentzian_moment_polynomial(power, &envelope_argument)?,
        ]))
    }

    fn delta_product(&self, expr: &Expr) -> Option<Expr> {
        let ExprView::Mul(factors) = expr.view() else {
            return None;
        };
        let mut argument = None;
        let mut residual = Vec::new();
        for factor in factors {
            if let Some(arg) = unary_arg(factor, "DiracDelta") {
                if argument.replace(arg).is_some() {
                    return None;
                }
            } else {
                residual.push(factor.clone());
            }
        }
        let argument = argument?;
        let (_, center) = self.affine_coordinates(argument)?;
        let multiplier = Expr::mul(residual);
        coefficients(&multiplier, self.source, MAX_ORDER, MAX_DEPTH)?;
        let value = sift_dirac_delta(&multiplier, argument, self.source)?;
        Some(Expr::mul([value, self.phase(center)]))
    }

    fn polynomial(&self, coeffs: &[Expr]) -> Expr {
        Expr::add(
            coeffs
                .iter()
                .enumerate()
                .filter(|(_, coeff)| !is_zero(coeff))
                .map(|(n, coeff)| {
                    if n == 0 {
                        return Expr::mul([coeff.clone(), dirac_delta(self.frequency.clone())]);
                    }
                    let delta =
                        Expr::apply("DiracDelta", [self.frequency.clone(), Expr::integer(n)]);
                    Expr::mul([
                        coeff.clone(),
                        imaginary_power(-self.direction.sign(), n),
                        integer_power(reciprocal(two_pi()), n),
                        delta,
                    ])
                }),
        )
    }

    fn affine_coordinates(&self, expr: &Expr) -> Option<(Expr, Expr)> {
        let (slope, intercept) = affine(expr, self.source)?;
        if !self.real_nonzero(&slope) || !real_parameter(&intercept) {
            return None;
        }
        let center = Expr::mul([negate(intercept), reciprocal(slope.clone())]);
        Some((slope, center))
    }

    fn real_nonzero(&self, value: &Expr) -> bool {
        real_parameter(value)
            && self
                .assumptions
                .decide(&Predicate::not_equal(value.clone(), Expr::integer(0)))
                == PredicateDecision::True
    }

    fn sign_of(&self, value: &Expr) -> Option<Ordering> {
        if !real_parameter(value) {
            return None;
        }
        if self.assumptions.decide(&Predicate::positive(value.clone())) == PredicateDecision::True {
            Some(Ordering::Greater)
        } else if self.assumptions.decide(&Predicate::negative(value.clone()))
            == PredicateDecision::True
        {
            Some(Ordering::Less)
        } else {
            value
                .as_rational()
                .filter(|value| value.is_zero())
                .map(|_| Ordering::Equal)
        }
    }

    fn magnitude(&self, value: Expr) -> Expr {
        match self.sign_of(&value) {
            Some(Ordering::Greater) => value,
            Some(Ordering::Less) => negate(value),
            _ => abs(value),
        }
    }

    fn kernel_slope(&self) -> Expr {
        Expr::mul([
            Expr::integer(self.direction.sign()),
            i(),
            two_pi(),
            self.frequency.clone(),
        ])
    }

    fn phase(&self, center: Expr) -> Expr {
        exp(Expr::mul([center, self.kernel_slope()]))
    }

    fn derivative_factor(&self, n: usize) -> Expr {
        if n == 0 {
            return Expr::integer(1);
        }
        Expr::mul([
            imaginary_power(-self.direction.sign(), n),
            integer_power(two_pi(), n),
            integer_power(self.frequency.clone(), n),
        ])
    }
}

fn exp_argument(expr: &Expr) -> Option<&Expr> {
    unary_arg(expr, "exp").or_else(|| unary_arg(expr, "Exp"))
}

fn exponential_factors(expr: &Expr) -> (Option<Expr>, Expr) {
    let mut exponents = Vec::new();
    let mut residual = Vec::new();
    for factor in factors(expr) {
        if let Some(arg) = exp_argument(factor) {
            exponents.push(arg.clone());
        } else if let ExprView::Pow { base, exponent } = factor.view()
            && exponent.sign() == num_bigint::Sign::Plus
            && let Some(arg) = exp_argument(base)
        {
            exponents.push(Expr::mul([Expr::integer(exponent.clone()), arg.clone()]));
        } else {
            residual.push(factor.clone());
        }
    }
    (
        (!exponents.is_empty()).then(|| Expr::add(exponents)),
        Expr::mul(residual),
    )
}

fn split_absolute_term<'a>(
    expr: &'a Expr,
    source: &Symbol,
) -> Option<(Option<(Expr, &'a Expr)>, Expr)> {
    let mut absolute = None;
    let mut residual = Vec::new();
    let terms = match expr.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(expr),
    };
    for term in terms {
        let mut argument = None;
        let mut coefficient = Vec::new();
        for factor in factors(term) {
            if let Some(arg) = unary_arg(factor, "abs").or_else(|| unary_arg(factor, "Abs"))
                && !independent(arg, source)
            {
                if argument.replace(arg).is_some() {
                    return None;
                }
            } else {
                coefficient.push(factor.clone());
            }
        }
        if let Some(arg) = argument {
            let coefficient = Expr::mul(coefficient);
            if !independent(&coefficient, source) || absolute.replace((coefficient, arg)).is_some()
            {
                return None;
            }
        } else {
            residual.push(term.clone());
        }
    }
    Some((absolute, Expr::add(residual)))
}

fn real_and_imaginary(expr: &Expr) -> Option<(Expr, Expr)> {
    if let ExprView::Add(terms) = expr.view() {
        let (real, imaginary): (Vec<_>, Vec<_>) = terms
            .iter()
            .map(real_and_imaginary)
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .unzip();
        return Some((Expr::add(real), Expr::add(imaginary)));
    }
    let imaginary_unit = i();
    let (imaginary, real): (Vec<_>, Vec<_>) = factors(expr)
        .iter()
        .partition(|factor| **factor == imaginary_unit);
    let coeff = Expr::mul(real.into_iter().cloned());
    if !real_parameter(&coeff) {
        return None;
    }
    match imaginary.len() {
        0 => Some((coeff, Expr::integer(0))),
        1 => Some((Expr::integer(0), coeff)),
        _ => None,
    }
}

fn gaussian_moments(coefficients: &[Expr], mean: Expr, variance: Expr) -> Option<Expr> {
    let mut previous = Expr::integer(0);
    let mut moment = Expr::integer(1);
    let mut terms = Vec::new();
    for (n, coeff) in coefficients.iter().enumerate() {
        crate::check_cancelled().ok()?;
        let current = Expr::mul([coeff.clone(), moment.clone()]);
        let next = Expr::add([
            Expr::mul([mean.clone(), moment.clone()]),
            Expr::mul([Expr::integer(n), variance.clone(), previous.clone()]),
        ]);
        previous = std::mem::replace(&mut moment, next);
        terms.push(current);
    }
    Some(Expr::add(terms))
}

// F_m(w) = π w^(1-2m) P_m(2πw|k|) e^(-2πw|k|), obtained from
// F_(m+1) = -F_m'(w)/(2m w); this makes
// P_(m+1) = ((2m-1)P_m + q(P_m - P_m'))/(2m).
fn lorentzian_moment_polynomial(power: usize, argument: &Expr) -> Option<Expr> {
    let mut coefficients = vec![BigRational::one()];
    for order in 1..power {
        crate::check_cancelled().ok()?;
        let mut next = vec![BigRational::zero(); coefficients.len() + 1];
        let denominator = num_bigint::BigInt::from(order) * 2u8;
        let leading = BigRational::new(&denominator - 1u8, denominator.clone());
        let scale = BigRational::new(num_bigint::BigInt::one(), denominator.clone());
        for (degree, coefficient) in coefficients.iter().enumerate() {
            crate::check_cancelled().ok()?;
            let factor = leading.clone()
                - BigRational::new(num_bigint::BigInt::from(degree), denominator.clone());
            next[degree] = next[degree].clone() + factor * coefficient.clone();
            next[degree + 1] = next[degree + 1].clone() + &scale * coefficient.clone();
        }
        coefficients = next;
    }
    Some(
        coefficients
            .iter()
            .rev()
            .fold(Expr::integer(0), |value, coefficient| {
                Expr::add([
                    Expr::mul([value, argument.clone()]),
                    Expr::from_normalized_rational(coefficient.clone()),
                ])
            }),
    )
}

fn positive_sqrt(value: Expr) -> Expr {
    let half = BigRational::new(1.into(), 2.into());
    match value.view() {
        ExprView::Rational(ratio) => Expr::mul([
            rational_power(Expr::integer(ratio.numer() * ratio.denom()), half),
            reciprocal(Expr::integer(ratio.denom().clone())),
        ]),
        ExprView::Mul(factors)
            if factors.iter().all(|factor| {
                crate::math::is_exact_positive(factor) == PredicateDecision::True
            }) =>
        {
            Expr::mul(factors.iter().cloned().map(positive_sqrt))
        }
        ExprView::Pow { base, exponent }
            if crate::math::is_exact_positive(base) == PredicateDecision::True =>
        {
            rational_power(base.clone(), BigRational::new(exponent.clone(), 2.into()))
        }
        _ => rational_power(value, half),
    }
}

fn quadratic_coefficients(expr: &Expr, source: &Symbol) -> Option<[Expr; 3]> {
    let mut coeffs = coefficients(expr, source, 2, MAX_DEPTH)?;
    coeffs.resize_with(3, || Expr::integer(0));
    Some(coeffs.try_into().expect("three quadratic coefficients"))
}

fn coefficients(expr: &Expr, source: &Symbol, limit: usize, depth: usize) -> Option<Vec<Expr>> {
    let depth = depth.checked_sub(1)?;
    crate::check_cancelled().ok()?;
    if independent(expr, source) {
        return scalar_factor(expr).then(|| vec![expr.clone()]);
    }
    match expr.view() {
        ExprView::Symbol(symbol) if symbol == source && limit > 0 => {
            Some(vec![Expr::integer(0), Expr::integer(1)])
        }
        ExprView::Add(terms) => {
            let mut sum = Vec::new();
            for term in terms {
                let part = coefficients(term, source, limit, depth)?;
                if sum.len() < part.len() {
                    sum.resize_with(part.len(), || Expr::integer(0));
                }
                for (value, coefficient) in sum.iter_mut().zip(part) {
                    crate::check_cancelled().ok()?;
                    *value = Expr::add([value.clone(), coefficient]);
                }
            }
            Some(sum)
        }
        ExprView::Mul(factors) => {
            factors
                .iter()
                .try_fold(vec![Expr::integer(1)], |product, factor| {
                    convolve(
                        &product,
                        &coefficients(factor, source, limit, depth)?,
                        limit,
                    )
                })
        }
        ExprView::Pow { base, exponent } => {
            let exponent = exponent.to_usize().filter(|&n| n <= limit)?;
            let base = coefficients(base, source, limit, depth)?;
            let mut factor = base;
            let mut power = exponent;
            let mut result = vec![Expr::integer(1)];
            while power != 0 {
                crate::check_cancelled().ok()?;
                if power & 1 != 0 {
                    result = convolve(&result, &factor, limit)?;
                }
                power >>= 1;
                if power != 0 {
                    factor = convolve(&factor, &factor, limit)?;
                }
            }
            Some(result)
        }
        _ => None,
    }
}

fn convolve(left: &[Expr], right: &[Expr], limit: usize) -> Option<Vec<Expr>> {
    let degree = left.len().checked_add(right.len())?.checked_sub(2)?;
    if degree > limit {
        return None;
    }
    let mut product = vec![Expr::integer(0); degree + 1];
    for (i, a) in left.iter().enumerate() {
        if is_zero(a) {
            continue;
        }
        for (j, b) in right.iter().enumerate() {
            crate::check_cancelled().ok()?;
            if !is_zero(b) {
                product[i + j] =
                    Expr::add([product[i + j].clone(), Expr::mul([a.clone(), b.clone()])]);
            }
        }
    }
    Some(product)
}

fn real_parameter(value: &Expr) -> bool {
    let mut real = true;
    value.visit_unique(|node| {
        if let ExprView::Function { function, args } = node.view() {
            real &= matches!(
                (function.name(), args),
                ("Pi" | "E", [])
                    | (
                        "abs" | "Abs" | "exp" | "Exp" | "sin" | "Sin" | "cos" | "Cos",
                        [_]
                    )
            );
        }
    });
    real
}

fn scalar_factor(value: &Expr) -> bool {
    let mut scalar = true;
    value.visit_unique(|node| {
        if let ExprView::Function { function, .. } = node.view() {
            scalar &= !matches!(function.name(), "DiracDelta" | PRINCIPAL_VALUE_RECIPROCAL);
        }
    });
    scalar
}

fn factors(expr: &Expr) -> &[Expr] {
    match expr.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(expr),
    }
}

fn negative_integer_power(expr: &Expr) -> Option<(&Expr, usize)> {
    let ExprView::Pow { mut base, exponent } = expr.view() else {
        return None;
    };
    let mut value = exponent.to_i64()?;
    while let ExprView::Pow {
        base: inner,
        exponent,
    } = base.view()
    {
        value = value.checked_mul(exponent.to_i64()?)?;
        base = inner;
    }
    let power = usize::try_from(value.checked_neg()?).ok()?;
    (power > 0).then_some((base, power))
}

fn independent(expr: &Expr, source: &Symbol) -> bool {
    !expr.contains_symbol(source)
}

fn order(args: &[Expr], default: usize) -> Option<usize> {
    match args {
        [] => Some(default),
        [n] => n
            .as_rational()
            .filter(|value| value.is_integer())?
            .to_integer()
            .to_usize(),
        _ => unreachable!("derivative arity was matched"),
    }
}

fn is_zero(expr: &Expr) -> bool {
    expr.as_rational().is_some_and(Zero::is_zero)
}
fn is_one(expr: &Expr) -> bool {
    expr.as_rational().is_some_and(One::is_one)
}
fn half() -> Expr {
    Expr::rational(1, 2).expect("fixed nonzero denominator")
}
fn pi() -> Expr {
    Expr::exact_constant(ExactConstant::Pi)
}
fn i() -> Expr {
    Expr::exact_constant(ExactConstant::ImaginaryUnit)
}
fn two_pi() -> Expr {
    Expr::mul([Expr::integer(2), pi()])
}
fn negate(expr: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expr])
}
fn reciprocal(expr: Expr) -> Expr {
    match expr.view() {
        ExprView::Mul(factors) => Expr::mul(factors.iter().cloned().map(reciprocal)),
        ExprView::Pow { base, exponent } => {
            Expr::pow(base.clone(), -exponent).expect("proved nonzero Fourier scale")
        }
        _ => Expr::pow(expr, -1).expect("proved nonzero Fourier scale"),
    }
}
fn integer_power(expr: Expr, n: usize) -> Expr {
    Expr::pow(expr, n).expect("positive integer power")
}
fn square(expr: Expr) -> Expr {
    integer_power(expr, 2)
}
fn rational_power(expr: Expr, n: BigRational) -> Expr {
    Expr::pow_rational(expr, n).expect("proved positive Fourier scale")
}
fn exp(expr: Expr) -> Expr {
    if is_zero(&expr) {
        Expr::integer(1)
    } else {
        Expr::apply("exp", [expr])
    }
}

fn imaginary_power(sign: i32, n: usize) -> Expr {
    match n % 4 {
        0 => Expr::integer(1),
        1 => Expr::mul([Expr::integer(sign), i()]),
        2 => Expr::integer(-1),
        3 => Expr::mul([Expr::integer(-sign), i()]),
        _ => unreachable!("modulo four"),
    }
}

#[cfg(test)]
mod tests {
    use super::super::assert_formula;
    use super::*;
    use crate::parse_expr;

    #[test]
    fn fourier_polynomial_and_delta_derivatives_above_sixteen() {
        let (x, k) = (Symbol::new("x"), Symbol::new("k"));
        let input = Expr::pow(Expr::symbol("x"), 17).unwrap();
        let spectrum = fourier_transform(&input, &x, &k).unwrap();
        let delta = Expr::apply("DiracDelta", [Expr::symbol("k"), Expr::integer(17)]);
        assert!(spectrum.subexprs().any(|term| term == &delta));
        assert!(fourier_transform(&delta, &k, &x).is_some());
    }

    #[test]
    fn repeated_lorentzian_power_matches_the_squared_pair() {
        let (x, k) = (Symbol::new("x"), Symbol::new("k"));
        let flat = parse_expr("(1+x^2)^-2").unwrap();
        let nested = Expr::pow(Expr::pow(parse_expr("1+x^2").unwrap(), 2).unwrap(), -1).unwrap();
        for input in [flat, nested] {
            let spectrum = fourier_transform(&input, &x, &k).expect("squared Lorentzian");
            assert_formula(
                &spectrum,
                &parse_expr("Pi()*(1/2+Pi()*abs(k))*exp(-2*Pi()*abs(k))").unwrap(),
            );
        }
    }

    #[test]
    fn cubic_lorentzian_moment_matches_the_recurrence() {
        let q = Expr::symbol("q");
        assert_eq!(
            lorentzian_moment_polynomial(3, &q).unwrap(),
            parse_expr("3/8+q*(3/8+1/8*q)").unwrap(),
        );
    }

    #[test]
    fn cubic_lorentzian_power_matches_the_third_moment() {
        let (x, k) = (Symbol::new("x"), Symbol::new("k"));
        let input = parse_expr("(1+x^2)^-3").unwrap();
        let spectrum = fourier_transform(&input, &x, &k).expect("cubic Lorentzian");
        assert_formula(
            &spectrum,
            &parse_expr("Pi()*(3/8+2*Pi()*abs(k)*(3/8+1/4*Pi()*abs(k)))*exp(-2*Pi()*abs(k))")
                .unwrap(),
        );
    }
}
