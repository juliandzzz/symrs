use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{GaussianRational, Polynomial, UniPolynomial};

use super::{
    HigherOrderOdeError, MAX_EXPRESSION_VISITS, MAX_INPUT_DEGREE, check_rational_input,
    dense_polynomial, elementary, polynomial_term, rational,
};
use crate::{Expr, ExprView, Symbol};

pub(super) fn particular_solution(
    coeffs: &[BigRational],
    forcing: &Expr,
    var: &Symbol,
    x: &Expr,
) -> Result<Expr, HigherOrderOdeError> {
    if !forcing.domain_conditions().is_empty() {
        return Err(HigherOrderOdeError::UnsupportedDomain);
    }
    let terms = match forcing.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(forcing),
    };
    let mut remaining = MAX_EXPRESSION_VISITS;
    let modes = terms
        .iter()
        .map(|term| Mode::parse(term, var, &mut remaining))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::add(
        modes.into_iter().map(|mode| mode.solve(coeffs, x)),
    ))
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

fn parse_polynomial(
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
