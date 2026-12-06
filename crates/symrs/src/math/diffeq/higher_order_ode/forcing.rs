use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::{GaussianRational, Polynomial, UniPolynomial};

use super::{
    HigherOrderOdeError, MAX_EXPRESSION_VISITS, MAX_INPUT_DEGREE, check_rational_input,
    dense_polynomial, elementary, polynomial_term, rational,
};
use crate::math::analysis::integral_transforms::inverse_laplace_transform_extended;
use crate::{DomainCondition, Expr, ExprView, Symbol};

const MAX_FORCING_TERMS: usize = 1_024;

pub(super) fn particular_solution(
    coeffs: &[BigRational],
    forcing: &Expr,
    var: &Symbol,
    x: &Expr,
) -> Result<Expr, HigherOrderOdeError> {
    let mut remaining = MAX_EXPRESSION_VISITS;
    if !forcing.domain_conditions().is_empty() {
        return reciprocal_harmonic_response(coeffs, forcing, var, x, &mut remaining);
    }
    let mut terms_left = MAX_FORCING_TERMS;
    let initial_terms = match forcing.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(forcing),
    };
    let mut particular = Vec::new();
    for term in initial_terms {
        match Mode::parse(term, var, &mut remaining) {
            Ok(mode) => particular.push(mode.solve(coeffs, x)),
            Err(HigherOrderOdeError::UnsupportedForcing) => {
                if let Some(response) = impulse_response(coeffs, term, var, &mut remaining)? {
                    particular.push(response);
                    continue;
                }
                for harmonic in harmonic_terms(term, 0, &mut terms_left)? {
                    particular.push(Mode::parse(&harmonic, var, &mut remaining)?.solve(coeffs, x));
                }
            }
            Err(error) => return Err(error),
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
    let mut remaining = MAX_EXPRESSION_VISITS;
    let polynomial = parse_polynomial(forcing, var, &mut remaining)?;
    Ok(Mode {
        polynomial,
        exponential: Affine::default(),
        trig: None,
    }
    .solve(coeffs, x))
}

fn impulse_response(
    coeffs: &[BigRational],
    term: &Expr,
    var: &Symbol,
    remaining: &mut usize,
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
    let Affine { slope, offset } = Affine::parse(&argument, var, remaining)?;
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
    inverse_laplace_transform_extended(&transform, &frequency, var)
        .map(Some)
        .ok_or(HigherOrderOdeError::UnsupportedForcing)
}

fn reciprocal_harmonic_response(
    coeffs: &[BigRational],
    forcing: &Expr,
    var: &Symbol,
    x: &Expr,
    remaining: &mut usize,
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
    let Affine { slope, .. } = Affine::parse(argument, var, remaining)?;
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

fn harmonic_terms(
    expr: &Expr,
    depth: usize,
    remaining: &mut usize,
) -> Result<Vec<Expr>, HigherOrderOdeError> {
    let limit = HigherOrderOdeError::ResourceLimit("forcing normalization");
    if depth == super::MAX_EXPRESSION_DEPTH || *remaining == 0 {
        return Err(limit);
    }
    *remaining -= 1;
    match expr.view() {
        ExprView::Add(terms) => {
            let mut expanded = Vec::new();
            for term in terms {
                expanded.extend(harmonic_terms(term, depth + 1, remaining)?);
            }
            Ok(expanded)
        }
        ExprView::Mul(factors) => {
            let mut terms = vec![Expr::integer(1)];
            for factor in factors {
                let choices = harmonic_terms(factor, depth + 1, remaining)?;
                let count = terms.len().saturating_mul(choices.len());
                *remaining = remaining.checked_sub(count).ok_or_else(|| limit.clone())?;
                terms = terms
                    .into_iter()
                    .flat_map(|term| {
                        choices
                            .iter()
                            .map(move |choice| Expr::mul([term.clone(), choice.clone()]))
                    })
                    .collect();
            }
            Ok(terms)
        }
        ExprView::Pow { base, exponent } if exponent == &BigInt::from(2) => {
            let ExprView::Function {
                function,
                args: [argument],
            } = base.view()
            else {
                return Ok(vec![expr.clone()]);
            };
            let sign = match function.name() {
                "sin" | "Sin" => -1,
                "cos" | "Cos" => 1,
                _ => return Ok(vec![expr.clone()]),
            };
            let half = |n: i32| rational(BigRational::new(n.into(), 2.into()));
            let twice = Expr::mul([Expr::integer(2), argument.clone()]);
            Ok(vec![
                half(1),
                Expr::mul([half(sign), Expr::apply("cos", [twice])]),
            ])
        }
        _ => Ok(vec![expr.clone()]),
    }
}

struct Mode {
    polynomial: UniPolynomial,
    exponential: Affine,
    trig: Option<Oscillation>,
}

impl Mode {
    fn parse(
        term: &Expr,
        var: &Symbol,
        remaining: &mut usize,
    ) -> Result<Self, HigherOrderOdeError> {
        let mut mode = Self {
            polynomial: UniPolynomial::one(),
            exponential: Affine::default(),
            trig: None,
        };
        let factors = match term.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(term),
        };
        for factor in factors {
            let recognized = match factor.view() {
                ExprView::Function {
                    function,
                    args: [argument],
                } => match function.name() {
                    "exp" | "Exp" => {
                        let affine = Affine::parse(argument, var, remaining)?;
                        mode.exponential.slope += affine.slope;
                        mode.exponential.offset += affine.offset;
                        true
                    }
                    "sin" | "Sin" | "cos" | "Cos" if mode.trig.is_none() => {
                        mode.trig = Some(Oscillation {
                            argument: Affine::parse(argument, var, remaining)?,
                            sine: matches!(function.name(), "sin" | "Sin"),
                        });
                        true
                    }
                    _ => false,
                },
                _ => false,
            };
            if !recognized {
                let polynomial = parse_polynomial(factor, var, remaining)?;
                if let (Some(a), Some(b)) = (mode.polynomial.degree(), polynomial.degree())
                    && a + b > MAX_INPUT_DEGREE
                {
                    return Err(HigherOrderOdeError::ResourceLimit(
                        "forcing polynomial degree",
                    ));
                }
                mode.polynomial = mode.polynomial.mul(&polynomial);
            }
        }
        Ok(mode)
    }

    fn solve(self, operator: &[BigRational], x: &Expr) -> Expr {
        let Some(degree) = self.polynomial.degree() else {
            return Expr::integer(0);
        };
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
        let rhs: Vec<_> = (0..=degree)
            .map(|k| real(self.polynomial.coefficient(k)) * unit.clone())
            .collect();
        let shifted = shift_operator(operator, &rate);
        let resonance = shifted
            .iter()
            .position(|q| !q.is_zero())
            .expect("translation preserves the nonzero leading coefficient");
        let solution = solve_polynomial(&shifted[resonance..], &rhs, resonance);
        certify(operator, &rate, &solution, &rhs);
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
        Expr::mul([exponential, mode])
    }
}

#[derive(Default)]
struct Affine {
    slope: BigRational,
    offset: BigRational,
}

impl Affine {
    fn parse(
        expr: &Expr,
        var: &Symbol,
        remaining: &mut usize,
    ) -> Result<Self, HigherOrderOdeError> {
        let polynomial = parse_polynomial(expr, var, remaining)?;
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

struct Oscillation {
    argument: Affine,
    sine: bool,
}

pub(in crate::math::diffeq) fn parse_polynomial(
    expr: &Expr,
    var: &Symbol,
    remaining: &mut usize,
) -> Result<UniPolynomial, HigherOrderOdeError> {
    check_rational_input(
        false,
        expr,
        var,
        remaining,
        &HigherOrderOdeError::UnsupportedForcing,
    )?;
    // The boundary has already excluded functions, noninteger powers and guards.
    let polynomial = Polynomial::from_expr(expr).expect("validated rational polynomial forcing");
    dense_polynomial(&polynomial, var, HigherOrderOdeError::UnsupportedForcing)
}

fn shift_operator(operator: &[BigRational], rate: &GaussianRational) -> Vec<GaussianRational> {
    let (leading, coefficients) = operator.split_last().expect("validated nonempty operator");
    let mut translated = vec![real(leading.clone())];
    for coefficient in coefficients.iter().rev() {
        translated.push(GaussianRational::zero());
        for j in (1..translated.len()).rev() {
            translated[j] = translated[j].clone() * rate.clone() + translated[j - 1].clone();
        }
        translated[0] = translated[0].clone() * rate.clone() + real(coefficient.clone());
    }
    translated
}

// Solve Q(D)u=p from the highest degree down, then integrate D^resonance v=u.
fn solve_polynomial(
    shifted: &[GaussianRational],
    rhs: &[GaussianRational],
    resonance: usize,
) -> Vec<GaussianRational> {
    let mut undetermined = vec![GaussianRational::zero(); rhs.len()];
    for i in (0..rhs.len()).rev() {
        let mut coefficient = rhs[i].clone();
        let mut falling = BigInt::one();
        for (k, (operator, term)) in shifted
            .iter()
            .skip(1)
            .zip(&undetermined[i + 1..])
            .enumerate()
        {
            falling *= i + k + 1;
            coefficient = coefficient
                - operator.clone() * term.clone() * GaussianRational::from_integer(falling.clone());
        }
        undetermined[i] = coefficient
            .try_div(&shifted[0])
            .expect("nonzero constant term of Q");
    }
    let mut integrated = vec![GaussianRational::zero(); resonance];
    integrated.extend(
        undetermined
            .into_iter()
            .enumerate()
            .map(|(i, coefficient)| {
                let rising: BigInt = (1..=resonance).map(|k| BigInt::from(i + k)).product();
                coefficient
                    .try_div(&GaussianRational::from_integer(rising))
                    .expect("positive factorial quotient")
            }),
    );
    integrated
}

fn certify(
    operator: &[BigRational],
    rate: &GaussianRational,
    solution: &[GaussianRational],
    rhs: &[GaussianRational],
) {
    let (leading, coefficients) = operator.split_last().expect("validated nonempty operator");
    let mut residual: Vec<_> = solution
        .iter()
        .map(|c| real(leading.clone()) * c.clone())
        .collect();
    // Evaluate the original operator at D+rate, independently of the triangular solve.
    for coefficient in coefficients.iter().rev() {
        let coefficient = real(coefficient.clone());
        for i in 0..residual.len() {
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
    assert_eq!(&residual[..rhs.len()], rhs, "exact forced-mode residual");
    assert!(residual[rhs.len()..].iter().all(GaussianRational::is_zero));
}

fn real(value: BigRational) -> GaussianRational {
    GaussianRational::from_rational(value).expect("normalized rational")
}
