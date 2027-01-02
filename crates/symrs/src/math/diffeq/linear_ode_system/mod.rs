//! Exact constant-coefficient initial values and local reduction of rational systems.

use std::collections::{BTreeMap, HashMap};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::{
    FactorizationError, FactorizationOutcome, RationalFunction, RationalFunctionMatrix,
    RationalFunctionMatrixError, UniPolynomial, factor_univariate_polynomial,
};
use thiserror::Error;

use crate::math::{DifferentiationError, differentiate};
use crate::traversal::substitute;
use crate::{Expr, ExprError, ExprView, Symbol};

mod cyclic_vector;
mod pfaffian;
mod reduction;

pub use cyclic_vector::{CyclicVectorError, CyclicVectorOperator, cyclic_vector_operator};
pub use pfaffian::{PfaffianConnection, PfaffianError, gauge_numerator};

pub use reduction::{
    MoserRank, MoserReduction, ReductionError, ReductionPoint, moser_rank, moser_reduce,
    super_reduce,
};

/// An exact real solution with zero residuals and certified initial values.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinearOdeSystemSolution {
    expressions: Box<[Expr]>,
    verification_residuals: Box<[Expr]>,
}

impl LinearOdeSystemSolution {
    /// Returns the solution components in the input matrix row order.
    pub fn expressions(&self) -> &[Expr] {
        &self.expressions
    }

    /// Returns the certified exact residuals `Y' - A Y`, in matrix row order.
    pub fn verification_residuals(&self) -> &[Expr] {
        &self.verification_residuals
    }
}

/// Invalid input, an unsupported system, or failed exact certification.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum LinearOdeSystemError {
    /// The active cancellation token or deadline stopped the solver.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// The matrix must be square and have one row per initial value.
    #[error("expected a nonempty square matrix and one initial value per row")]
    InvalidDimensions,
    /// A raw ratio with denominator zero is not rational.
    #[error("linear ODE system data contains a zero denominator")]
    InvalidRational,
    /// The resolvent has poles not expressible by the supported exact modes.
    #[error("unsupported spectrum in a coupled linear ODE block of size {size}")]
    UnsupportedCoupledBlock { size: usize },
    /// Exact resolvent factorization exhausted polynomial resources.
    #[error("spectral resource bound exceeded in a coupled linear ODE block of size {size}")]
    SpectralResourceLimit { size: usize },
    /// The exact resolvent matrix could not be solved.
    #[error(transparent)]
    Resolvent(#[from] RationalFunctionMatrixError),
    /// Factoring an exact resolvent denominator failed.
    #[error(transparent)]
    SpectralFactorization(#[from] FactorizationError),
    /// A generated residual was nonzero or an initial value did not match.
    #[error("constructed linear ODE system failed exact residual or initial-value certification")]
    VerificationFailed,
    /// An expression constructor rejected a generated exact expression.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// The expression differentiator rejected a generated exact expression.
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
}

/// Solves `Y' = A Y`, `Y(x0) = Y0` for an exact rational constant matrix and initial data.
///
/// Independent blocks may occur in any order. All size-two and permutably triangular
/// blocks are supported. Other blocks are supported
/// when the exact resolvent has rational poles, simple quadratic poles, or
/// simple poles from pure cubics `t^3 - d`.
/// This includes irrational real roots, complex conjugate roots, and repeated
/// rational roots (including nontrivial Jordan blocks).
///
/// # Errors
/// Rejects invalid matrix dimensions, invalid rational data, and unsupported coupled
/// blocks. A solution must pass exact residual and initial-value verification.
pub fn solve_linear_ode_system(
    matrix: &[Vec<BigRational>],
    independent: &Symbol,
    initial_point: &BigRational,
    initial_values: &[BigRational],
) -> Result<LinearOdeSystemSolution, LinearOdeSystemError> {
    let dimension = matrix.len();
    symrs_core::check_cancelled()?;
    if dimension == 0
        || initial_values.len() != dimension
        || matrix.iter().any(|row| row.len() != dimension)
    {
        return Err(LinearOdeSystemError::InvalidDimensions);
    }
    let matrix = matrix
        .iter()
        .map(|row| {
            symrs_core::check_cancelled()?;
            row.iter()
                .map(normalize_rational)
                .collect::<Result<Vec<_>, LinearOdeSystemError>>()
        })
        .collect::<Result<Vec<Vec<_>>, _>>()?;
    let initial_values = initial_values
        .iter()
        .map(normalize_rational)
        .collect::<Result<Vec<_>, _>>()?;
    let initial_point = normalize_rational(initial_point)?;
    let time = Expr::symbol(independent.name());
    let mut expressions = vec![Expr::integer(0); dimension];
    for block in independent_blocks(&matrix)? {
        if let [first, second] = block.as_slice() {
            let pair = solve_pair(&matrix, &initial_values, &time, [*first, *second])?;
            [expressions[*first], expressions[*second]] = pair;
        } else if let Some(order) = triangular_order(&matrix, block.clone())? {
            solve_triangular_block(&matrix, &initial_values, &time, order, &mut expressions)?;
        } else {
            solve_spectral_block(
                &matrix,
                &initial_values,
                independent,
                &time,
                &block,
                &mut expressions,
            )?;
        }
    }
    // The autonomous equation is unchanged by the translation t = x - x0.
    let residuals = certify_origin_residuals(&matrix, independent, &expressions)?;
    let expressions =
        translate_and_check_initial(expressions, time, initial_point, initial_values)?;
    Ok(LinearOdeSystemSolution {
        expressions: expressions.into_boxed_slice(),
        verification_residuals: residuals.into_boxed_slice(),
    })
}

fn normalize_rational(value: &BigRational) -> Result<BigRational, LinearOdeSystemError> {
    if value.denom().is_zero() {
        return Err(LinearOdeSystemError::InvalidRational);
    }
    Ok(BigRational::new(
        value.numer().clone(),
        value.denom().clone(),
    ))
}

fn independent_blocks(
    matrix: &[Vec<BigRational>],
) -> Result<Vec<Vec<usize>>, symrs_core::Cancelled> {
    let mut seen = vec![false; matrix.len()];
    let mut blocks = Vec::new();
    for root in 0..matrix.len() {
        if seen[root] {
            continue;
        }
        let mut block = vec![root];
        seen[root] = true;
        let mut next = 0;
        while next < block.len() {
            symrs_core::check_cancelled()?;
            let row = block[next];
            for (col, seen) in seen.iter_mut().enumerate() {
                if !*seen && (!matrix[row][col].is_zero() || !matrix[col][row].is_zero()) {
                    block.push(col);
                    *seen = true;
                }
            }
            next += 1;
        }
        blocks.push(block);
    }
    Ok(blocks)
}

fn solve_pair(
    matrix: &[Vec<BigRational>],
    initial_values: &[BigRational],
    time: &Expr,
    [first, second]: [usize; 2],
) -> Result<[Expr; 2], ExprError> {
    let half_trace =
        (&matrix[first][first] + &matrix[second][second]) / BigRational::from_integer(2.into());
    let diagonal = &matrix[first][first] - &half_trace;
    let upper = &matrix[first][second];
    let lower = &matrix[second][first];
    let delta = &diagonal * &diagonal + upper * lower;
    let (even, odd) = quadratic_modes(&half_trace, &delta, time)?;

    let y_first = &initial_values[first];
    let y_second = &initial_values[second];
    let b_y_first = &diagonal * y_first + upper * y_second;
    let b_y_second = lower * y_first - diagonal * y_second;
    Ok([
        Expr::add([scale(y_first, &even), scale(&b_y_first, &odd)]),
        Expr::add([scale(y_second, &even), scale(&b_y_second, &odd)]),
    ])
}

// For B = A - tr(A) I/2, Cayley–Hamilton gives B² = delta I.
fn quadratic_modes(
    center: &BigRational,
    delta: &BigRational,
    time: &Expr,
) -> Result<(Expr, Expr), ExprError> {
    let growth = exp_rate(center, time);
    if delta.is_zero() {
        return Ok((growth.clone(), Expr::mul([growth, time.clone()])));
    }
    let radicand = delta.abs();
    let frequency = Expr::pow_rational(
        Expr::from_normalized_rational(radicand.clone()),
        BigRational::new(1.into(), 2.into()),
    )?;
    let angle = Expr::mul([frequency.clone(), time.clone()]);
    let (cosine, sine) = if delta.is_positive() {
        ("cosh", "sinh")
    } else {
        ("cos", "sin")
    };
    Ok((
        Expr::mul([growth.clone(), Expr::apply(cosine, [angle.clone()])]),
        // 1/sqrt(d) = sqrt(d)/d for d > 0, with no symbolic division guard.
        Expr::mul([
            growth,
            Expr::from_normalized_rational(radicand.recip()),
            frequency,
            Expr::apply(sine, [angle]),
        ]),
    ))
}

// The coefficient at index k multiplies t^k e^(rate t).
fn triangular_order(
    matrix: &[Vec<BigRational>],
    mut pending: Vec<usize>,
) -> Result<Option<Vec<usize>>, symrs_core::Cancelled> {
    let mut order = Vec::with_capacity(pending.len());
    while !pending.is_empty() {
        symrs_core::check_cancelled()?;
        let Some(next) = pending.iter().position(|&row| {
            pending
                .iter()
                .all(|&col| col == row || matrix[row][col].is_zero())
        }) else {
            return Ok(None);
        };
        order.push(pending.swap_remove(next));
    }
    Ok(Some(order))
}

fn solve_triangular_block(
    matrix: &[Vec<BigRational>],
    initial_values: &[BigRational],
    time: &Expr,
    order: Vec<usize>,
    expressions: &mut [Expr],
) -> Result<(), LinearOdeSystemError> {
    let mut solved: Vec<(usize, BTreeMap<BigRational, Vec<BigRational>>)> =
        Vec::with_capacity(order.len());
    for row in order {
        symrs_core::check_cancelled()?;
        let diagonal = &matrix[row][row];
        let mut polynomials = BTreeMap::<BigRational, Vec<BigRational>>::new();
        for (col, rhs) in &solved {
            let coefficient = &matrix[row][*col];
            if coefficient.is_zero() {
                continue;
            }
            for (rate, polynomial) in rhs {
                let forcing = polynomials.entry(rate.clone()).or_default();
                if forcing.len() < polynomial.len() {
                    forcing.resize(polynomial.len(), BigRational::zero());
                }
                for (term, source) in forcing.iter_mut().zip(polynomial) {
                    *term += coefficient * source;
                }
            }
        }
        polynomials.entry(diagonal.clone()).or_default();
        let mut homogeneous_value = initial_values[row].clone();
        for (rate, polynomial) in &mut polynomials {
            // Solve P' + (rate - diagonal) P = forcing in descending degree.
            let gap = rate - diagonal;
            if gap.is_zero() {
                for (degree, coefficient) in polynomial.iter_mut().enumerate() {
                    *coefficient /= BigRational::from_integer((degree + 1).into());
                }
                polynomial.insert(0, BigRational::zero());
            } else {
                let mut higher = BigRational::zero();
                for (degree, coefficient) in polynomial.iter_mut().enumerate().rev() {
                    let next_degree = BigRational::from_integer((degree + 1).into());
                    *coefficient = (&*coefficient - &higher * next_degree) / &gap;
                    higher.clone_from(coefficient);
                }
                homogeneous_value -= higher;
            }
        }
        polynomials
            .get_mut(diagonal)
            .expect("diagonal rate is present")[0] = homogeneous_value;
        let mut terms = Vec::new();
        for (rate, polynomial) in &polynomials {
            let growth = exp_rate(rate, time);
            for (degree, coefficient) in polynomial.iter().enumerate() {
                if !coefficient.is_zero() {
                    let power = if degree == 0 {
                        Expr::integer(1)
                    } else {
                        Expr::pow(time.clone(), degree)?
                    };
                    terms.push(Expr::mul([
                        Expr::from_normalized_rational(coefficient.clone()),
                        power,
                        growth.clone(),
                    ]));
                }
            }
        }
        expressions[row] = Expr::add(terms);
        solved.push((row, polynomials));
    }
    Ok(())
}

fn solve_spectral_block(
    matrix: &[Vec<BigRational>],
    initial_values: &[BigRational],
    variable: &Symbol,
    time: &Expr,
    block: &[usize],
    expressions: &mut [Expr],
) -> Result<(), LinearOdeSystemError> {
    let size = block.len();
    // Form the exact resolvent (sI-A)^(-1) Y0 and invert its rational poles.
    let entries = block
        .iter()
        .flat_map(|&row| {
            block.iter().map(move |&col| {
                let shifted = if row == col {
                    BigRational::one()
                } else {
                    BigRational::zero()
                };
                let polynomial = UniPolynomial::from_coefficients([-&matrix[row][col], shifted]);
                RationalFunction::from_polynomial(polynomial.to_polynomial(variable))
            })
        })
        .collect();
    let rhs = block
        .iter()
        .map(|&row| RationalFunction::from_rational(initial_values[row].clone()))
        .collect();
    let resolvent = RationalFunctionMatrix::new(size, size, entries)?;
    let response = resolvent.solve(&RationalFunctionMatrix::new(size, 1, rhs)?)?;
    for (&row, component) in block.iter().zip(response.entries()) {
        expressions[row] = inverse_laplace(component, variable, time, size)?;
    }
    Ok(())
}

fn inverse_laplace(
    response: &RationalFunction,
    variable: &Symbol,
    time: &Expr,
    size: usize,
) -> Result<Expr, LinearOdeSystemError> {
    let convert = |polynomial| {
        UniPolynomial::from_polynomial(polynomial, variable, size)
            .map_err(|_| LinearOdeSystemError::VerificationFailed)
    };
    let factors = match factor_univariate_polynomial(response.denominator())? {
        FactorizationOutcome::Complete(factors) => factors,
        FactorizationOutcome::ResourceExhausted(_) => {
            return Err(LinearOdeSystemError::SpectralResourceLimit { size });
        }
        _ => return Err(LinearOdeSystemError::VerificationFailed),
    };
    let scale = factors.unit().recip();
    let numerator = convert(response.numerator())?.scale(&scale);
    let denominator = convert(response.denominator())?.scale(&scale);
    if numerator.degree() >= denominator.degree() {
        return Err(LinearOdeSystemError::VerificationFailed);
    }
    let mut modes = Vec::new();
    for factor in factors.factors() {
        let q = convert(factor.polynomial())?;
        let multiplicity = factor.multiplicity();
        let supported = matches!((q.degree(), multiplicity), (Some(1), _) | (Some(2), 1))
            || (multiplicity == 1 && is_pure_cubic(&q));
        if !supported {
            return Err(LinearOdeSystemError::UnsupportedCoupledBlock { size });
        }
        let modulus = (0..multiplicity).fold(UniPolynomial::one(), |p, _| p.mul(&q));
        let cofactor = denominator
            .exact_quotient(&modulus)
            .ok_or(LinearOdeSystemError::VerificationFailed)?;
        // By the polynomial CRT, the primary numerator is N/G mod Q^m
        // where G = denominator / Q^m is coprime to Q.
        let inverse = cofactor
            .inverse_mod(&modulus)?
            .ok_or(LinearOdeSystemError::VerificationFailed)?;
        let mut remaining = numerator
            .mul(&inverse)
            .try_residue(&modulus)?
            .ok_or(LinearOdeSystemError::VerificationFailed)?;
        for pole_order in (1..=multiplicity).rev() {
            let (quotient, residue) = remaining.div_rem(&q).expect("nonzero monic factor");
            remaining = quotient;
            if !residue.is_zero() {
                modes.push(invert_pole(&q, &residue, pole_order, time)?);
            }
        }
    }
    Ok(Expr::add(modes))
}

fn invert_pole(
    q: &UniPolynomial,
    residue: &UniPolynomial,
    order: u32,
    time: &Expr,
) -> Result<Expr, ExprError> {
    if q.degree() == Some(1) {
        let factorial = (1..order).fold(BigRational::one(), |n, k| {
            n * BigRational::from_integer(k.into())
        });
        return Ok(Expr::mul([
            Expr::from_normalized_rational(residue.coefficient(0) / factorial),
            if order == 1 {
                Expr::integer(1)
            } else {
                Expr::pow(time.clone(), order - 1)?
            },
            exp_rate(&-q.coefficient(0), time),
        ]));
    }
    if is_pure_cubic(q) {
        return invert_pure_cubic(-q.coefficient(0), residue, time);
    }
    // Write (u s + v)/Q(s) as u(s-center)/Q(s) + (u*center+v)/Q(s).
    let center = -q.coefficient(1) / BigRational::from_integer(2.into());
    let delta = &center * &center - q.coefficient(0);
    let (even, odd) = quadratic_modes(&center, &delta, time)?;
    let u = residue.coefficient(1);
    let v = residue.coefficient(0) + &u * center;
    // Keep each mode additive so the derivative and A*Y use the same basis.
    Ok(Expr::add([scale(&u, &even), scale(&v, &odd)]))
}

fn is_pure_cubic(q: &UniPolynomial) -> bool {
    q.degree() == Some(3) && q.coefficient(1).is_zero() && q.coefficient(2).is_zero()
}

fn invert_pure_cubic(
    d: BigRational,
    residue: &UniPolynomial,
    time: &Expr,
) -> Result<Expr, ExprError> {
    // At a pole r, N(r)/(3*r^2) = a0 + a1*r + a2*r^2 using r^3 = d.
    let three = BigRational::from_integer(3.into());
    let a0 = residue.coefficient(2) / &three;
    let a1 = residue.coefficient(0) / (&three * &d);
    let a2 = residue.coefficient(1) / (&three * &d);
    let r = Expr::pow_rational(Expr::from_normalized_rational(d), three.recip())?;
    let r2 = Expr::mul([r.clone(), r.clone()]);
    let sqrt3 = Expr::pow_rational(Expr::integer(3), BigRational::new(1.into(), 2.into()))?;
    let half = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
    let real_exponential = Expr::apply("exp", [Expr::mul([r.clone(), time.clone()])]);
    let pair_exponential = Expr::apply(
        "exp",
        [Expr::mul([
            Expr::integer(-1),
            half.clone(),
            r.clone(),
            time.clone(),
        ])],
    );
    let angle = Expr::mul([half, sqrt3.clone(), r.clone(), time.clone()]);
    let cosine = Expr::mul([
        pair_exponential.clone(),
        Expr::apply("cos", [angle.clone()]),
    ]);
    let sine = Expr::mul([pair_exponential, Expr::apply("sin", [angle])]);
    // The pair is r*(-1 ± i*sqrt(3))/2. Render additive terms so the
    // kernel combines exact radical coefficients in both residual and initial checks.
    Ok(Expr::add([
        scale(&a0, &real_exponential),
        scale(&a1, &Expr::mul([r.clone(), real_exponential.clone()])),
        scale(&a2, &Expr::mul([r2.clone(), real_exponential])),
        scale(&(&a0 + &a0), &cosine),
        scale(&-&a1, &Expr::mul([r.clone(), cosine.clone()])),
        scale(&-&a2, &Expr::mul([r2.clone(), cosine])),
        scale(&-a1, &Expr::mul([r, sqrt3.clone(), sine.clone()])),
        scale(&a2, &Expr::mul([r2, sqrt3, sine])),
    ]))
}

fn certify_origin_residuals(
    matrix: &[Vec<BigRational>],
    independent: &Symbol,
    expressions: &[Expr],
) -> Result<Vec<Expr>, LinearOdeSystemError> {
    let mut residuals = Vec::with_capacity(matrix.len());
    let zero = Expr::integer(0);
    for (row, expression) in matrix.iter().zip(expressions) {
        symrs_core::check_cancelled()?;
        let mut terms = vec![differentiate(expression, independent)?];
        for (coefficient, component) in row.iter().zip(expressions) {
            if coefficient.is_zero() {
                continue;
            }
            let summands = match component.view() {
                ExprView::Add(terms) => terms,
                _ => std::slice::from_ref(component),
            };
            let negative = -coefficient;
            terms.extend(summands.iter().map(|term| scale(&negative, term)));
        }
        let residual = Expr::add(terms);
        if residual != zero {
            return Err(LinearOdeSystemError::VerificationFailed);
        }
        residuals.push(residual);
    }
    Ok(residuals)
}

fn translate_and_check_initial(
    expressions: Vec<Expr>,
    time: Expr,
    point: BigRational,
    initial_values: Vec<BigRational>,
) -> Result<Vec<Expr>, LinearOdeSystemError> {
    let point_expr = Expr::from_normalized_rational(point.clone());
    let shift = HashMap::from([(
        time.clone(),
        Expr::add([time.clone(), Expr::from_normalized_rational(-point)]),
    )]);
    let at_initial = HashMap::from([(time, point_expr)]);
    let origin_values = [("exp", 1), ("cosh", 1), ("cos", 1), ("sinh", 0), ("sin", 0)]
        .into_iter()
        .map(|(head, value)| (Expr::apply(head, [Expr::integer(0)]), Expr::integer(value)))
        .collect();
    expressions
        .into_iter()
        .zip(initial_values)
        .map(|(expression, value)| {
            let translated = substitute(&expression, &shift)?;
            let at_point = substitute(&translated, &at_initial)?;
            let exact = substitute(&at_point, &origin_values)?;
            if exact != Expr::from_normalized_rational(value) {
                return Err(LinearOdeSystemError::VerificationFailed);
            }
            Ok(translated)
        })
        .collect()
}

fn exp_rate(rate: &BigRational, time: &Expr) -> Expr {
    if rate.is_zero() {
        Expr::integer(1)
    } else {
        Expr::apply("exp", [scale(rate, time)])
    }
}

fn scale(coefficient: &BigRational, term: &Expr) -> Expr {
    Expr::mul([
        Expr::from_normalized_rational(coefficient.clone()),
        term.clone(),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn systems_exceeding_the_former_dimension_and_dense_thresholds() {
        let x = Symbol::new("x");
        for (size, coupled) in [(20, false), (7, true)] {
            let mut matrix = vec![vec![BigRational::zero(); size]; size];
            for (i, row) in matrix.iter_mut().enumerate() {
                if coupled {
                    row.fill(BigRational::one());
                } else {
                    row[i] = BigRational::one();
                }
            }
            let solution = solve_linear_ode_system(
                &matrix,
                &x,
                &BigRational::zero(),
                &vec![BigRational::one(); size],
            )
            .unwrap();
            assert_eq!(solution.expressions().len(), size);
            assert!(solution.verification_residuals().iter().all(Expr::is_zero));
        }
    }

    #[test]
    fn inverts_pure_cubic_resolvent_with_certified_initial_values() {
        let x = Symbol::new("x");
        let rational = |n: i32| BigRational::from_integer(n.into());
        for d in [2, -2] {
            let matrix = [[0, 0, d], [1, 0, 0], [0, 1, 0]].map(|row| row.map(rational).to_vec());
            for (point, initial) in [(0, [1, 0, 0]), (1, [1, 2, -3])] {
                let solution =
                    solve_linear_ode_system(&matrix, &x, &rational(point), &initial.map(rational))
                        .unwrap();
                assert_eq!(solution.expressions().len(), 3);
                assert!(solution.verification_residuals().iter().all(Expr::is_zero));
                assert!(
                    solution
                        .expressions()
                        .iter()
                        .all(|expr| expr.domain_conditions().is_empty())
                );
            }
        }
    }
}
