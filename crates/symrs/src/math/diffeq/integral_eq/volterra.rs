use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::integral_transforms::inverse_laplace_transform_extended;
use crate::math::{
    LAPLACE_TIME_DOMAIN_PREDICATE, LaplaceTransformOutcome, MAX_PARTIAL_FRACTION_DEGREE,
    PolynomialConversionError, laplace_transform,
};
use crate::{Expr, RationalFunction, Symbol, UniPolynomial};

use super::{
    IntegralEquationError, NeumannLimits, Result, distinct, independent, integral,
    replace_coordinate,
};

/// A rational exponential-polynomial difference kernel `k(x-t)` on `0 ≤ t ≤ x`.
/// The constructor caches its exact one-sided Laplace transform.
#[derive(Clone, Debug)]
pub struct VolterraConvolution {
    time: Symbol,
    frequency: Symbol,
    kernel_image: RationalFunction,
}

/// Convolution equation with lower integration endpoint zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VolterraKind {
    /// `∫_0^x k(x-t) u(t) dt = f(x)`.
    First,
    /// `u(x) = f(x) + coupling ∫_0^x k(x-t) u(t) dt`.
    Second { coupling: BigRational },
}

/// Equivalent constant-coefficient ODE and its full initial jet at zero.
/// `coefficients[j]` multiplies `u^(j)`, and `initial_derivatives[j]` is `u^(j)(0)`.
/// An order-zero equation is algebraic and has an empty initial jet.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VolterraOdeReduction {
    pub coefficients: Vec<BigRational>,
    pub forcing: Expr,
    pub initial_derivatives: Vec<BigRational>,
}

impl VolterraConvolution {
    /// Interprets `kernel` as the lag profile in `time`. The supported class
    /// is finite sums of rational polynomials times exponentials of rational rates.
    ///
    /// # Errors
    /// Returns an error for conflicting coordinates, an unsupported kernel, or work limits.
    pub fn new(time: Symbol, frequency: Symbol, kernel: &Expr) -> Result<Self> {
        distinct(&time, &frequency)?;
        let kernel_image = forward(kernel, &time, &frequency)?;
        Ok(Self {
            time,
            frequency,
            kernel_image,
        })
    }

    /// Solves by one-sided Laplace convolution and returns a classical solution on
    /// nonnegative time. Forcing has the same exponential-polynomial class as the kernel.
    ///
    /// # Errors
    /// Returns an error if either transform is unsupported, if first-kind data
    /// would require distributions at zero, or if a degree/work bound is exceeded.
    pub fn solve_laplace(&self, forcing: &Expr, kind: &VolterraKind) -> Result<Expr> {
        let forcing = forward(forcing, &self.time, &self.frequency)?;
        let image = match kind {
            VolterraKind::First => {
                if self.kernel_image.is_zero() {
                    return Err(IntegralEquationError::DegenerateConvolution);
                }
                let image = forcing.div(&self.kernel_image)?;
                let (numerator, denominator) = self.polynomials(&image)?;
                if numerator.degree() >= denominator.degree() {
                    return Err(IntegralEquationError::IncompatibleOrigin);
                }
                image
            }
            VolterraKind::Second { coupling } => {
                let scaled = self
                    .kernel_image
                    .mul(&RationalFunction::from_rational(coupling.clone()))?;
                forcing.div(&RationalFunction::one().sub(&scaled)?)?
            }
        };
        self.inverse(&image)
    }

    /// Eliminates the convolution. If `L{k} = Q/P`, the equations are
    /// `Q(D)u = P(D)f` (first kind) and `(P(D)-λQ(D))u = P(D)f` (second kind).
    /// Initial derivatives enforce the integral equation, not just its differentiated form.
    ///
    /// # Errors
    /// Returns an error for unsupported forcing, degenerate first-kind kernels,
    /// incompatible origin data, or exhausted transform/differentiation bounds.
    pub fn reduce_to_ode(
        &self,
        forcing: &Expr,
        kind: &VolterraKind,
    ) -> Result<VolterraOdeReduction> {
        let image = forward(forcing, &self.time, &self.frequency)?;
        let (q, p) = self.polynomials(&self.kernel_image)?;
        let (f_num, f_den) = self.polynomials(&image)?;
        let order = p.degree().expect("rational denominator is nonzero");
        let f_jet = origin_jet(&f_num, &f_den, order);
        let (operator, initial_derivatives) = match kind {
            VolterraKind::First => {
                let q_degree = q
                    .degree()
                    .ok_or(IntegralEquationError::DegenerateConvolution)?;
                let relative_degree = order - q_degree;
                if f_jet[..relative_degree].iter().any(|jet| !jet.is_zero()) {
                    return Err(IntegralEquationError::IncompatibleOrigin);
                }
                let kernel_jet = origin_jet(&q, &p, order);
                let diagonal = q.leading_coefficient().expect("nonzero numerator")
                    / p.leading_coefficient().expect("nonzero denominator");
                let initial = convolution_initial_jet(
                    &f_jet[relative_degree..],
                    &kernel_jet[relative_degree..],
                    &-BigRational::one(),
                    &diagonal,
                );
                (q, initial)
            }
            VolterraKind::Second { coupling } => {
                let kernel_jet = origin_jet(&q, &p, order.saturating_sub(1));
                let initial =
                    convolution_initial_jet(&f_jet, &kernel_jet, coupling, &BigRational::one());
                (p.sub(&q.scale(coupling)), initial)
            }
        };
        Ok(VolterraOdeReduction {
            coefficients: operator.coefficients().to_vec(),
            forcing: apply_operator(&p, forcing, &self.time)?,
            initial_derivatives,
        })
    }

    /// The finite convolution resolvent `Σ λ^(m-1) k^{*m}`, for `1 ≤ m ≤ terms`.
    /// Uses the convolution theorem for the iterates and makes no convergence claim.
    ///
    /// # Errors
    /// Returns an error if the requested term count or transform degree exceeds
    /// a bound, or if the inverse transform cannot be computed exactly.
    pub fn neumann_resolvent(
        &self,
        coupling: &BigRational,
        terms: usize,
        limits: NeumannLimits,
    ) -> Result<Expr> {
        limits.check(terms)?;
        if terms == 0 {
            return self.inverse(&RationalFunction::zero());
        }
        if coupling.is_zero() || self.kernel_image.is_zero() {
            return self.inverse(&self.kernel_image);
        }
        let (_, denominator) = self.polynomials(&self.kernel_image)?;
        check_transform_degree(denominator.degree().unwrap_or(0).saturating_mul(terms))?;
        let scaled = self
            .kernel_image
            .mul(&RationalFunction::from_rational(coupling.clone()))?;
        let mut sum = self.kernel_image.clone();
        for _ in 1..terms {
            sum = self.kernel_image.add(&scaled.mul(&sum)?)?;
        }
        self.inverse(&sum)
    }

    fn inverse(&self, image: &RationalFunction) -> Result<Expr> {
        // Continuation of the rational transform is taken on a right half-plane;
        // the inverse backend records the nonnegative-time guard.
        inverse_laplace_transform_extended(&image.to_expr()?, &self.frequency, &self.time)?
            .ok_or(IntegralEquationError::InverseLaplaceUnavailable)
    }

    fn polynomials(&self, image: &RationalFunction) -> Result<(UniPolynomial, UniPolynomial)> {
        let convert = |polynomial| match UniPolynomial::from_polynomial(
            polynomial,
            &self.frequency,
            MAX_PARTIAL_FRACTION_DEGREE,
        ) {
            Ok(value) => Ok(value),
            Err(PolynomialConversionError::DegreeLimit { maximum, .. }) => {
                Err(IntegralEquationError::TransformDegreeLimit { maximum })
            }
            Err(PolynomialConversionError::VariableMismatch(_)) => {
                unreachable!("certified transform is rational in frequency alone")
            }
        };
        Ok((convert(image.numerator())?, convert(image.denominator())?))
    }
}

/// Computes `Σ_{m=1}^terms λ^(m-1) K_m` for `K_1 = kernel` and
/// `K_{m+1}(x,t) = ∫_t^x K(x,z) K_m(z,t) dz`; no convergence is asserted.
/// Each iterate uses the certified proper integral after a change to the unit interval.
///
/// # Errors
/// Returns an error for conflicting coordinates, a term limit, or an integral that
/// cannot be certified (the supported multivariate family includes polynomial kernels).
pub fn volterra_neumann_resolvent(
    kernel: &Expr,
    x: &Symbol,
    t: &Symbol,
    coupling: &Expr,
    terms: usize,
    limits: NeumannLimits,
) -> Result<Expr> {
    distinct(x, t)?;
    independent(coupling, x, "coupling")?;
    independent(coupling, t, "coupling")?;
    limits.check(terms)?;
    match terms {
        0 => return Ok(Expr::integer(0)),
        1 => return Ok(kernel.clone()),
        _ => {}
    }
    let used = kernel
        .free_symbols_iter()
        .chain(coupling.free_symbols_iter())
        .chain([x, t])
        .collect::<BTreeSet<_>>();
    let coordinate = (0..)
        .map(|i| Symbol::new(format!("volterra_unit_{i}")))
        .find(|variable| !used.contains(variable))
        .expect("finite set of symbols");
    let unit = Expr::symbol(coordinate.name());
    let t_expr = Expr::symbol(t.name());
    let width = &Expr::symbol(x.name()) - &t_expr;
    let point = &t_expr + &(&width * &unit);
    let outer = replace_coordinate(kernel, t, point.clone())?;
    let bounds = (BigRational::zero(), BigRational::one());
    let scale = coupling * &width;
    let mut sum = kernel.clone();
    for _ in 1..terms {
        let inner = replace_coordinate(&sum, x, point.clone())?;
        sum = kernel + &(&scale * &integral(&(&outer * &inner), &coordinate, &bounds)?);
    }
    Ok(sum)
}

fn forward(expression: &Expr, time: &Symbol, frequency: &Symbol) -> Result<RationalFunction> {
    independent(expression, frequency, "convolution input")?;
    let time_guard = crate::DomainCondition::predicate(
        LAPLACE_TIME_DOMAIN_PREDICATE,
        [Expr::symbol(time.name())],
    );
    let expression = if expression.domain_conditions() == [time_guard] {
        expression.without_conditions()
    } else {
        expression.clone()
    };
    let value = match laplace_transform(&expression, time, frequency) {
        LaplaceTransformOutcome::Exact(value) => value,
        LaplaceTransformOutcome::Unsupported(reason) => {
            return Err(IntegralEquationError::ForwardLaplaceUnsupported(reason));
        }
        LaplaceTransformOutcome::ResourceLimit(reason) => {
            return Err(IntegralEquationError::WorkLimit(reason));
        }
    };
    // Before expanding the fraction, bound the degree of the common denominator.
    let mut poles = BTreeMap::<_, usize>::new();
    for term in value.certificate().terms() {
        let order = UniPolynomial::sparse_degree(term.polynomial(), time)
            .expect("certificate polynomial is univariate")
            .map_or(0, |degree| degree + 1);
        let current = poles.entry(term.rate()).or_default();
        *current = (*current).max(order);
    }
    check_transform_degree(poles.values().sum())?;
    Ok(RationalFunction::from_expr_algebraic(value.expression())?)
}

fn check_transform_degree(degree: usize) -> Result<()> {
    if degree > MAX_PARTIAL_FRACTION_DEGREE {
        return Err(IntegralEquationError::TransformDegreeLimit {
            maximum: MAX_PARTIAL_FRACTION_DEGREE,
        });
    }
    Ok(())
}

// The coefficient of s^(-j-1) in a strictly proper Laplace image is f^(j)(0).
fn origin_jet(num: &UniPolynomial, den: &UniPolynomial, order: usize) -> Vec<BigRational> {
    let degree = den.degree().expect("rational denominator is nonzero");
    let leading = den
        .leading_coefficient()
        .expect("rational denominator is nonzero");
    let mut jet = Vec::with_capacity(order);
    for j in 0..order {
        let mut value = degree
            .checked_sub(j + 1)
            .map_or_else(BigRational::zero, |i| num.coefficient(i));
        for i in 1..=j.min(degree) {
            value -= den.coefficient(degree - i) * &jet[j - i];
        }
        jet.push(value / leading);
    }
    jet
}

// Solve the triangular initial-derivative system from the differentiated convolution.
fn convolution_initial_jet(
    forcing: &[BigRational],
    kernel: &[BigRational],
    scale: &BigRational,
    diagonal: &BigRational,
) -> Vec<BigRational> {
    let mut result = Vec::with_capacity(forcing.len());
    for (j, value) in forcing.iter().enumerate() {
        let convolved: BigRational = kernel
            .iter()
            .zip(result.iter().rev())
            .take(j)
            .map(|(k, u)| k * u)
            .sum();
        result.push((value + scale * convolved) / diagonal);
    }
    result
}

fn apply_operator(operator: &UniPolynomial, forcing: &Expr, time: &Symbol) -> Result<Expr> {
    let mut derivative = forcing.clone();
    let mut terms = Vec::with_capacity(operator.coefficients().len());
    for (i, coefficient) in operator.coefficients().iter().enumerate() {
        if i != 0 {
            derivative = crate::math::differentiate(&derivative, time)?;
        }
        if !coefficient.is_zero() {
            terms.push(&Expr::from_normalized_rational(coefficient.clone()) * &derivative);
        }
    }
    Ok(Expr::add(terms))
}
