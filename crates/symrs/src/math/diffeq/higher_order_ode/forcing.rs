//! Forcing decomposition and certified inversion of exponential-polynomial modes.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::rational::univariate::UniPolynomialExprError;
use symrs_algebra::{GaussianRational, PolynomialConversionError, UniPolynomial};
use symrs_core::{TryFold, check_cancelled};

use super::{HigherOrderOdeError, elementary, polynomial_error, polynomial_term, rational};
use crate::math::analysis::integral_transforms::inverse_laplace_transform_extended;
use crate::{DomainCondition, Expr, ExprView, Symbol};

pub(super) fn particular_solution(
    coeffs: &[BigRational],
    forcing: &Expr,
    var: &Symbol,
    x: &Expr,
) -> Result<Expr, HigherOrderOdeError> {
    if !forcing.domain_conditions().is_empty() {
        return reciprocal_harmonic_response(coeffs, forcing, var, x);
    }
    if !forcing
        .subexprs()
        .any(|node| matches!(node.view(), ExprView::Function { .. }))
    {
        return polynomial_particular(coeffs, forcing, var, x);
    }
    let initial_terms = match forcing.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(forcing),
    };
    let mut particular = Vec::new();
    let mut regular = Vec::new();
    for term in initial_terms {
        check_cancelled()?;
        if let Some(response) = impulse_response(coeffs, term, var)? {
            particular.push(response);
        } else {
            regular.push(term.clone());
        }
    }
    if !regular.is_empty() {
        for (mode, coefficient) in Harmonics(var).try_fold(&Expr::add(regular))? {
            let polynomial = parse_polynomial(&coefficient, var)?;
            particular.push(mode.solve(coeffs, &polynomial, x)?);
        }
    }
    Ok(Expr::add(particular))
}

pub(in crate::math::diffeq) fn polynomial_particular(
    coeffs: &[BigRational],
    forcing: &Expr,
    var: &Symbol,
    x: &Expr,
) -> Result<Expr, HigherOrderOdeError> {
    Mode::default().solve(coeffs, &parse_polynomial(forcing, var)?, x)
}

pub(in crate::math::diffeq) fn parse_polynomial(
    expr: &Expr,
    var: &Symbol,
) -> Result<UniPolynomial, HigherOrderOdeError> {
    check_cancelled()?;
    UniPolynomial::from_expr(expr, var, usize::MAX).map_err(|error| match error {
        UniPolynomialExprError::Polynomial(e) => {
            polynomial_error(e, HigherOrderOdeError::UnsupportedForcing)
        }
        UniPolynomialExprError::Conversion(PolynomialConversionError::DegreeLimit { .. }) => {
            HigherOrderOdeError::ResourceLimit("dense polynomial representation")
        }
        _ => HigherOrderOdeError::UnsupportedForcing,
    })
}

fn impulse_response(
    coeffs: &[BigRational],
    term: &Expr,
    var: &Symbol,
) -> Result<Option<Expr>, HigherOrderOdeError> {
    let Some((amplitude, argument)) = rational_multiple_of(term, |factor| {
        let ExprView::Function {
            function,
            args: [argument],
        } = factor.view()
        else {
            return None;
        };
        (function.name() == "DiracDelta").then(|| argument.clone())
    }) else {
        return Ok(None);
    };
    let Affine { slope, offset } = Affine::parse(&argument, var)?;
    if slope.is_zero() || coeffs.len() != 3 {
        return Err(HigherOrderOdeError::UnsupportedForcing);
    }
    let delay = -offset / &slope;
    if delay.is_negative() {
        return Err(HigherOrderOdeError::UnsupportedForcing);
    }
    let frequency = Symbol::new(if var.name() == "s" { "s0" } else { "s" });
    let s = Expr::symbol(frequency.name());
    let operator = Expr::add(
        coeffs
            .iter()
            .enumerate()
            .map(|(degree, q)| polynomial_term(rational(q.clone()), &s, degree)),
    );
    let reciprocal = Expr::pow(operator, -1).expect("nonzero polynomial transfer denominator");
    let delay_factor = elementary("exp", Expr::mul([rational(-delay), s]), 1);
    let transform = Expr::mul([rational(amplitude / slope.abs()), delay_factor, reciprocal]);
    inverse_laplace_transform_extended(&transform, &frequency, var)?
        .map(Some)
        .ok_or(HigherOrderOdeError::UnsupportedForcing)
}

fn reciprocal_harmonic_response(
    coeffs: &[BigRational],
    forcing: &Expr,
    var: &Symbol,
    x: &Expr,
) -> Result<Expr, HigherOrderOdeError> {
    let [c, b, a] = coeffs else {
        return Err(HigherOrderOdeError::UnsupportedDomain);
    };
    let [DomainCondition::NonZero(guard)] = forcing.domain_conditions() else {
        return Err(HigherOrderOdeError::UnsupportedDomain);
    };
    let Some((amplitude, denominator)) =
        rational_multiple_of(&forcing.without_conditions(), |factor| {
            let ExprView::Pow { base, exponent } = factor.view() else {
                return None;
            };
            (exponent == &BigInt::from(-1)).then(|| base.clone())
        })
    else {
        return Err(HigherOrderOdeError::UnsupportedDomain);
    };
    let ExprView::Function {
        function,
        args: [argument],
    } = denominator.view()
    else {
        return Err(HigherOrderOdeError::UnsupportedDomain);
    };
    let (other, sign) = match function.name() {
        "cos" | "Cos" => ("sin", 1),
        "sin" | "Sin" => ("cos", -1),
        _ => return Err(HigherOrderOdeError::UnsupportedDomain),
    };
    let Affine { slope, .. } = Affine::parse(argument, var)?;
    if &denominator != guard || !b.is_zero() || slope.is_zero() || a * &slope * &slope != *c {
        return Err(HigherOrderOdeError::UnsupportedDomain);
    }
    // Variation of parameters in the phase-matched sine/cosine basis.
    // log(g^2)/2 is log|g| on every component of the original domain g != 0.
    let logarithm = Expr::apply(
        "log",
        [Expr::pow(denominator.clone(), 2).expect("positive power")],
    );
    let linear = Expr::mul([
        Expr::integer(sign),
        x.clone(),
        Expr::apply(other, [argument.clone()]),
    ]);
    let log_term = Expr::mul([
        denominator,
        logarithm,
        rational((BigRational::from_integer(2.into()) * &slope).recip()),
    ]);
    Ok(Expr::mul([
        rational(amplitude / (a * &slope)),
        Expr::add([linear, log_term]),
    ])
    .with_conditions(forcing.domain_conditions().iter().cloned()))
}

fn rational_multiple_of(
    term: &Expr,
    accept: impl Fn(&Expr) -> Option<Expr>,
) -> Option<(BigRational, Expr)> {
    let factors = match term.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(term),
    };
    let mut amplitude = BigRational::one();
    let mut matched = None;
    for factor in factors {
        if let Some(value) = factor.as_rational() {
            amplitude *= value;
        } else if matched.is_none() {
            matched = Some(accept(factor)?);
        } else {
            return None;
        }
    }
    Some((amplitude, matched?))
}

// Keep polynomial factors intact and collect like envelopes before distribution.
// A shared product of sums is folded once, not once per expanded path.
struct Harmonics<'a>(&'a Symbol);

type Modes = BTreeMap<Mode, Expr>;

impl TryFold for Harmonics<'_> {
    type Output = Modes;
    type Error = HigherOrderOdeError;

    fn shortcut(&mut self, node: &Expr) -> Result<Option<Modes>, Self::Error> {
        let mut mode = Mode::default();
        let mut terms = Modes::new();
        let (function, argument, squared) = match node.view() {
            ExprView::Add(_) | ExprView::Mul(_) => return Ok(None),
            ExprView::Function {
                function,
                args: [argument],
            } => (function, argument, false),
            ExprView::Pow { base, exponent }
                if exponent == &BigInt::from(2)
                    && let ExprView::Function {
                        function,
                        args: [argument],
                    } = base.view() =>
            {
                (function, argument, true)
            }
            _ => return Ok(Some(Modes::from([(mode, node.clone())]))),
        };
        let mut coefficient = Expr::integer(1);
        match function.name() {
            "exp" | "Exp" if !squared => mode.exponential = Affine::parse(argument, self.0)?,
            "sin" | "Sin" | "cos" | "Cos" => {
                let sine = matches!(function.name(), "sin" | "Sin");
                let mut argument = Affine::parse(argument, self.0)?;
                if squared {
                    let half = Expr::rational(1, 2).expect("nonzero denominator");
                    terms.insert(Mode::default(), half.clone());
                    coefficient = if sine { -half } else { half };
                    argument.slope *= BigInt::from(2);
                    argument.offset *= BigInt::from(2);
                }
                mode.trig = Some(Oscillation {
                    argument,
                    sine: sine && !squared,
                });
            }
            _ => return Err(HigherOrderOdeError::UnsupportedForcing),
        }
        terms.insert(mode, coefficient);
        Ok(Some(terms))
    }

    fn fold(&mut self, node: &Expr, children: Vec<Modes>) -> Result<Modes, Self::Error> {
        if children
            .iter()
            .zip(node.children())
            .all(|(m, child)| m.len() == 1 && m.get(&Mode::default()) == Some(child))
        {
            return Ok(Modes::from([(Mode::default(), node.clone())]));
        }
        if matches!(node.view(), ExprView::Add(_)) {
            return collect_modes(children.into_iter().flatten());
        }
        let mut product = Modes::from([(Mode::default(), Expr::integer(1))]);
        for factor in children {
            let mut terms = BTreeMap::<Mode, Vec<Expr>>::new();
            for (a, p) in &product {
                for (b, q) in &factor {
                    check_cancelled()?;
                    terms.entry(a.product(b)?).or_default().push(p * q);
                }
            }
            product = combine_coefficients(terms);
        }
        Ok(product)
    }
}

fn collect_modes(terms: impl Iterator<Item = (Mode, Expr)>) -> Result<Modes, HigherOrderOdeError> {
    let mut groups = BTreeMap::<Mode, Vec<Expr>>::new();
    for (mode, polynomial) in terms {
        check_cancelled()?;
        groups.entry(mode).or_default().push(polynomial);
    }
    Ok(combine_coefficients(groups))
}

fn combine_coefficients(terms: BTreeMap<Mode, Vec<Expr>>) -> Modes {
    terms
        .into_iter()
        .map(|(mode, values)| (mode, Expr::add(values)))
        .collect()
}

#[derive(Clone, Default, Eq, Ord, PartialEq, PartialOrd)]
struct Mode {
    exponential: Affine,
    trig: Option<Oscillation>,
}

impl Mode {
    fn product(&self, other: &Self) -> Result<Self, HigherOrderOdeError> {
        if self.trig.is_some() && other.trig.is_some() {
            return Err(HigherOrderOdeError::UnsupportedForcing);
        }
        Ok(Self {
            exponential: Affine {
                slope: &self.exponential.slope + &other.exponential.slope,
                offset: &self.exponential.offset + &other.exponential.offset,
            },
            trig: self.trig.as_ref().or(other.trig.as_ref()).cloned(),
        })
    }

    fn solve(
        self,
        operator: &[BigRational],
        polynomial: &UniPolynomial,
        x: &Expr,
    ) -> Result<Expr, HigherOrderOdeError> {
        if polynomial.is_zero() {
            return Ok(Expr::integer(0));
        }
        let rate = GaussianRational::new(
            self.exponential.slope.clone(),
            self.trig
                .as_ref()
                .map_or_else(BigRational::zero, |trig| trig.argument.slope.clone()),
        )
        .expect("validated rational rates");
        // Represent sine as Re(-i * exp(i*t)), cosine as Re(exp(i*t)).
        let unit = if self.trig.as_ref().is_some_and(|trig| trig.sine) {
            -GaussianRational::imaginary_unit()
        } else {
            GaussianRational::one()
        };
        let mut rhs = Vec::with_capacity(polynomial.coefficients().len());
        for coefficient in polynomial.coefficients() {
            check_cancelled()?;
            rhs.push(real(coefficient.clone()) * unit.clone());
        }
        let solution = solve_mode(operator, &rate, &rhs)?;
        let exponential = elementary("exp", self.exponential.expression(x), 1);
        let real_part = Expr::add(
            solution
                .iter()
                .enumerate()
                .map(|(degree, c)| polynomial_term(rational(c.real_part().clone()), x, degree)),
        );
        let mode =
            if let Some(trig) = self.trig {
                let argument = trig.argument.expression(x);
                let negative_imaginary =
                    Expr::add(solution.iter().enumerate().map(|(degree, c)| {
                        polynomial_term(rational(-c.imaginary_part()), x, degree)
                    }));
                Expr::add([
                    Expr::mul([real_part, elementary("cos", argument.clone(), 1)]),
                    Expr::mul([negative_imaginary, elementary("sin", argument, 0)]),
                ])
            } else {
                assert!(solution.iter().all(GaussianRational::is_real));
                real_part
            };
        Ok(Expr::mul([exponential, mode]))
    }
}

#[derive(Clone, Default, Eq, Ord, PartialEq, PartialOrd)]
struct Affine {
    slope: BigRational,
    offset: BigRational,
}

impl Affine {
    fn parse(expr: &Expr, var: &Symbol) -> Result<Self, HigherOrderOdeError> {
        let polynomial = parse_polynomial(expr, var)?;
        if polynomial.degree() > Some(1) {
            return Err(HigherOrderOdeError::UnsupportedForcing);
        }
        Ok(Self {
            slope: polynomial.coefficient(1),
            offset: polynomial.coefficient(0),
        })
    }

    fn expression(self, x: &Expr) -> Expr {
        Expr::add([
            Expr::mul([rational(self.slope), x.clone()]),
            rational(self.offset),
        ])
    }
}

#[derive(Clone, Eq, Ord, PartialEq, PartialOrd)]
struct Oscillation {
    argument: Affine,
    sine: bool,
}

// Solve P(D + rate) v = rhs and replay P itself, not the translated system.
pub(in crate::math::diffeq) fn solve_mode(
    operator: &[BigRational],
    rate: &GaussianRational,
    rhs: &[GaussianRational],
) -> Result<Vec<GaussianRational>, HigherOrderOdeError> {
    check_cancelled()?;
    if rhs.is_empty() {
        return Ok(Vec::new());
    }
    let shifted = shift_operator(operator, rate)?;
    let resonance = shifted
        .iter()
        .position(|q| !q.is_zero())
        .expect("nonzero differential operator");
    let solution = solve_polynomial(&shifted[resonance..], rhs, resonance)?;
    certify(operator, rate, &solution, rhs)?;
    Ok(solution)
}

fn shift_operator(
    operator: &[BigRational],
    rate: &GaussianRational,
) -> Result<Vec<GaussianRational>, HigherOrderOdeError> {
    if rate.is_zero() {
        return operator
            .iter()
            .map(|q| {
                check_cancelled()?;
                Ok(real(q.clone()))
            })
            .collect();
    }
    let (leading, coefficients) = operator.split_last().expect("validated nonempty operator");
    let mut translated = vec![real(leading.clone())];
    for coefficient in coefficients.iter().rev() {
        translated.push(GaussianRational::zero());
        for j in (1..translated.len()).rev() {
            check_cancelled()?;
            translated[j] = translated[j].clone() * rate.clone() + translated[j - 1].clone();
        }
        translated[0] = translated[0].clone() * rate.clone() + real(coefficient.clone());
    }
    Ok(translated)
}

// Solve Q(D)u=p from the highest degree down, then integrate D^resonance v=u.
fn solve_polynomial(
    shifted: &[GaussianRational],
    rhs: &[GaussianRational],
    resonance: usize,
) -> Result<Vec<GaussianRational>, HigherOrderOdeError> {
    let mut undetermined = vec![GaussianRational::zero(); rhs.len()];
    for i in (0..rhs.len()).rev() {
        check_cancelled()?;
        let mut coefficient = rhs[i].clone();
        let mut falling = BigInt::one();
        for (k, (operator, term)) in shifted
            .iter()
            .skip(1)
            .zip(&undetermined[i + 1..])
            .enumerate()
        {
            check_cancelled()?;
            falling *= i + k + 1;
            if operator.is_zero() || term.is_zero() {
                continue;
            }
            coefficient = coefficient
                - operator.clone() * term.clone() * GaussianRational::from_integer(falling.clone());
        }
        undetermined[i] = coefficient
            .try_div(&shifted[0])
            .expect("nonzero constant term of Q");
    }
    if resonance == 0 {
        return Ok(undetermined);
    }
    let mut integrated = Vec::new();
    integrated
        .try_reserve_exact(
            resonance
                .checked_add(rhs.len())
                .ok_or(HigherOrderOdeError::ResourceLimit("resonant degree"))?,
        )
        .map_err(|_| HigherOrderOdeError::ResourceLimit("resonant degree"))?;
    let mut rising = BigInt::one();
    for k in 1..=resonance {
        check_cancelled()?;
        rising *= k;
        integrated.push(GaussianRational::zero());
    }
    // (i+r)!/i! advances with one multiplication and an exact division.
    for (i, coefficient) in undetermined.into_iter().enumerate() {
        check_cancelled()?;
        if i != 0 {
            rising *= i + resonance;
            rising /= i;
        }
        integrated.push(
            coefficient
                .try_div(&GaussianRational::from_integer(rising.clone()))
                .expect("positive factorial quotient"),
        );
    }
    Ok(integrated)
}

fn certify(
    operator: &[BigRational],
    rate: &GaussianRational,
    solution: &[GaussianRational],
    rhs: &[GaussianRational],
) -> Result<(), HigherOrderOdeError> {
    let (leading, coefficients) = operator.split_last().expect("validated nonempty operator");
    let mut residual: Vec<_> = solution
        .iter()
        .map(|c| real(leading.clone()) * c.clone())
        .collect();
    // Evaluate the original operator at D+rate, independently of the triangular solve.
    for coefficient in coefficients.iter().rev() {
        let coefficient = real(coefficient.clone());
        for i in 0..residual.len() {
            check_cancelled()?;
            let derivative = residual
                .get(i + 1)
                .map_or_else(GaussianRational::zero, |c| {
                    c.clone() * GaussianRational::from_integer(i + 1)
                });
            residual[i] = derivative
                + rate.clone() * residual[i].clone()
                + coefficient.clone() * solution[i].clone();
        }
    }
    if &residual[..rhs.len()] != rhs || residual[rhs.len()..].iter().any(|q| !q.is_zero()) {
        return Err(HigherOrderOdeError::VerificationFailed);
    }
    Ok(())
}

fn real(value: BigRational) -> GaussianRational {
    GaussianRational::from_rational(value).expect("normalized rational")
}
