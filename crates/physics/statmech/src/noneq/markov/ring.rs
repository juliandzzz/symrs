//! Exact winding-current large deviations for bidirectional two- and three-state rings.

use num_rational::BigRational;
use num_traits::Signed;
use symrs::SymbolicExprMatrix;
use symrs::math::solving::real_algebraic::{RealAlgebraic, real_roots};
use symrs_algebra::Polynomial;
use symrs_core::{Expr, ExprError};

use super::{JumpChannel, MarkovChain, MarkovError, exponential, log_positive, positive_guard};

/// The largest real root of an exact polynomial with expression coefficients.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LargestRealRoot {
    coefficients: Vec<Expr>,
}

impl LargestRealRoot {
    /// Coefficients in ascending order, including the leading one.
    pub fn coefficients(&self) -> &[Expr] {
        &self.coefficients
    }

    /// Returns an exact root with a rational isolating interval, not a floating-point estimate.
    ///
    /// # Errors
    /// Requires unguarded rational coefficients. Propagates exact root-isolation
    /// errors and resource limits.
    pub fn isolate(&self) -> Result<RealAlgebraic, MarkovError> {
        if self
            .coefficients
            .iter()
            .any(|c| c.as_rational().is_none() || !c.domain_conditions().is_empty())
        {
            return Err(MarkovError::NonRationalPolynomial);
        }
        let polynomial =
            Polynomial::from_expr(&evaluate(&self.coefficients, &Expr::symbol("lambda")))?;
        real_roots(&polynomial)?
            .pop()
            .ok_or(MarkovError::NoRealRoot)
    }
}

/// An exact spectral value in closed form or as a branch-selected polynomial root.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RingSpectralValue {
    ClosedForm(Expr),
    LargestRealRoot(LargestRealRoot),
}

/// Ring whose channel `i` is oriented from state `i` to `(i+1) mod n`.
///
/// Two states require two physically distinct channels; a single reversible
/// link on two states has no winding current. A winding is counted by net
/// crossings of channel zero. Counting ±1/n on every jump gives the same
/// long-time current since the observables differ by a bounded endpoint term.
#[derive(Clone, Debug)]
pub struct MarkovRing {
    chain: MarkovChain,
    zero_field_polynomial: Vec<Expr>,
    forward_product: Expr,
    reverse_product: Expr,
}

impl MarkovRing {
    /// Creates a ring from its ordered `[forward, reverse]` channel rates.
    ///
    /// # Errors
    /// Rejects channel counts other than two or three and rates that are known
    /// not to be strictly positive. Symbolic rates carry positivity guards.
    pub fn new(rates: Vec<[Expr; 2]>) -> Result<Self, MarkovError> {
        let states = rates.len();
        if !(2..=3).contains(&states)
            || rates
                .iter()
                .flatten()
                .any(|rate| rate.as_rational().is_some_and(|r| !r.is_positive()))
        {
            return Err(MarkovError::InvalidRing);
        }
        let channels = rates
            .into_iter()
            .enumerate()
            .map(|(i, [forward, reverse])| JumpChannel::new(i, (i + 1) % states, forward, reverse))
            .collect::<Result<Vec<_>, _>>()?;
        let forward_product = channels.iter().map(|edge| edge.rates().0).product();
        let reverse_product = channels.iter().map(|edge| edge.rates().1).product();
        let zero_field_polynomial = zero_field_polynomial(&channels);
        let chain = MarkovChain::new(states, channels)?;
        Ok(Self {
            chain,
            zero_field_polynomial,
            forward_product,
            reverse_product,
        })
    }

    pub fn chain(&self) -> &MarkovChain {
        &self.chain
    }

    /// Cycle affinity `A = log(Π forward / Π reverse)`. The real-field GC
    /// reflection is `z ↦ -A-z` for the tilt `exp(z * winding)`.
    ///
    /// # Errors
    /// Propagates exact expression errors.
    pub fn affinity(&self) -> Result<Expr, MarkovError> {
        Ok(log_positive(
            self.forward_product.div(&self.reverse_product)?,
        ))
    }

    /// Fugacity version of the GC reflection: `x ↦ (Π reverse)/(x Π forward)`.
    /// The entire tilted characteristic polynomial is invariant under it.
    ///
    /// # Errors
    /// Rejects a non-positive rational fugacity and propagates expression errors.
    pub fn reflected_fugacity(&self, fugacity: &Expr) -> Result<Expr, MarkovError> {
        let fugacity = guard_fugacity(fugacity)?;
        Ok(self
            .reverse_product
            .div(&(&self.forward_product * fugacity))?)
    }

    /// Tilts net crossings of the first channel with a real counting field.
    ///
    /// # Errors
    /// Propagates matrix construction errors.
    pub fn tilted_generator(&self, field: &Expr) -> Result<SymbolicExprMatrix, MarkovError> {
        let mut increments = vec![[Expr::integer(0), Expr::integer(0)]; self.chain.states()];
        increments[0] = [Expr::integer(1), Expr::integer(-1)];
        self.chain.tilted_generator(field, &increments, None)
    }

    /// Coefficients of `det(lambda I - tilted_generator(log(x)))` in ascending
    /// order, using `x = exp(z)` as the positive counting fugacity.
    ///
    /// # Errors
    /// Rejects a non-positive rational fugacity and propagates expression errors.
    pub fn characteristic_polynomial(&self, fugacity: &Expr) -> Result<Vec<Expr>, MarkovError> {
        let fugacity = guard_fugacity(fugacity)?;
        let tilt = &self.forward_product * (&fugacity - 1)
            + &self.reverse_product * (fugacity.pow_i64(-1)? - 1);
        let mut coefficients = self.zero_field_polynomial.clone();
        coefficients[0] = -tilt;
        Ok(coefficients)
    }

    /// Perron SCGF as a function of the real counting field.
    /// Exact `log(x)` with positive rational `x` uses the rational fugacity `x`,
    /// preserving any input conditions.
    ///
    /// # Errors
    /// Propagates exact expression errors.
    pub fn scgf(&self, field: &Expr) -> Result<RingSpectralValue, MarkovError> {
        self.scgf_at_fugacity(&exponential(field.clone()))
    }

    /// Perron SCGF at `z = log(fugacity)`: the upper quadratic root for two
    /// states and the largest real cubic root for three states.
    ///
    /// # Errors
    /// Rejects a non-positive rational fugacity and propagates expression errors.
    pub fn scgf_at_fugacity(&self, fugacity: &Expr) -> Result<RingSpectralValue, MarkovError> {
        let coefficients = self.characteristic_polynomial(fugacity)?;
        if self.chain.states() == 2 {
            let half_exit = half(&coefficients[1]);
            Ok(RingSpectralValue::ClosedForm(
                square_root(&half_exit * &half_exit - &coefficients[0])? - half_exit,
            ))
        } else {
            Ok(RingSpectralValue::LargestRealRoot(LargestRealRoot {
                coefficients,
            }))
        }
    }

    /// Exact Legendre–Fenchel rate `I(j) = sup_z (j*z - lambda(z))` for real `j`.
    /// For three states the saddle SCGF is an exact largest-real-root of a
    /// sextic; see [`RingRate`] for reconstructing the rate and optimal tilt.
    /// The winding is not an endpoint term, so the positive-rate tilted chain
    /// has strictly positive asymptotic winding variance and a strictly convex
    /// SCGF. On the Perron branch its derivative ranges over all real currents.
    /// Above the minimum SCGF, the squared saddle equation therefore has one
    /// physical solution and no larger solution: `P(ell)+U+W` is positive there
    /// and `P'(ell)>0`, so undoing the square gives `abs(j) = abs(lambda'(z))`.
    ///
    /// # Errors
    /// Propagates exact expression errors.
    pub fn legendre_rate(&self, current: &Expr) -> Result<RingRate<'_>, MarkovError> {
        let squared_current = current * current;
        let sum = &self.forward_product + &self.reverse_product;
        let product = &self.forward_product * &self.reverse_product;
        let saddle = if self.chain.states() == 2 {
            let half_exit = half(&self.zero_field_polynomial[1]);
            let c = &half_exit * &half_exit - &sum;
            let radical = square_root(&squared_current * (&c + &squared_current) + &product)?;
            RingSpectralValue::ClosedForm(
                square_root(c + 2 * (&squared_current + radical))? - half_exit,
            )
        } else {
            // Squaring P(lambda)+U+W and j P'(lambda) eliminates the fugacity.
            let mut shifted = self.zero_field_polynomial.clone();
            shifted[0] = sum;
            let derivative = derivative(&shifted);
            let mut coefficients = polynomial_square(&shifted);
            for (term, derivative_square) in
                coefficients.iter_mut().zip(polynomial_square(&derivative))
            {
                *term = &*term - &squared_current * derivative_square;
            }
            coefficients[0] = &coefficients[0] - 4 * product;
            RingSpectralValue::LargestRealRoot(LargestRealRoot { coefficients })
        };
        Ok(RingRate {
            ring: self,
            current: current.clone(),
            saddle,
        })
    }
}

/// Exact Legendre rate represented by its saddle SCGF value `ell` and the
/// expression `j*log(x) - ell`, where `x` is recovered without a sign ambiguity.
/// The Gallavotti–Cohen rate symmetry is `I(j) - I(-j) = -A*j`.
#[derive(Clone, Debug)]
pub struct RingRate<'a> {
    ring: &'a MarkovRing,
    current: Expr,
    saddle: RingSpectralValue,
}

impl RingRate<'_> {
    /// Exact SCGF value at the maximizing field, not the maximizing field itself.
    pub fn saddle_scgf(&self) -> &RingSpectralValue {
        &self.saddle
    }

    /// Returns the closed-form rate for a two-state ring, or `None` if the
    /// saddle is represented by a branch-selected root.
    ///
    /// # Errors
    /// Propagates exact expression errors.
    pub fn closed_form(&self) -> Result<Option<Expr>, MarkovError> {
        match &self.saddle {
            RingSpectralValue::ClosedForm(value) => self.rate_expression(value).map(Some),
            RingSpectralValue::LargestRealRoot(_) => Ok(None),
        }
    }

    /// Exact fugacity at the saddle, in terms of `ell = saddle_scgf()`. A
    /// symbolic `ell` is a free placeholder to be bound to the selected root.
    ///
    /// # Errors
    /// Propagates expression errors and rejects a non-positive rational
    /// fugacity (possible only if the supplied `ell` is not the selected root).
    pub fn fugacity_expression(&self, ell: &Expr) -> Result<Expr, MarkovError> {
        let polynomial = &self.ring.zero_field_polynomial;
        let positive_sum =
            evaluate(polynomial, ell) + &self.ring.forward_product + &self.ring.reverse_product;
        let signed_difference = &self.current * evaluate(&derivative(polynomial), ell);
        let fugacity = (positive_sum + signed_difference).div(&(2 * &self.ring.forward_product))?;
        guard_fugacity(&fugacity)
    }

    /// Rate expression with the same binding for `ell` as [`Self::fugacity_expression`].
    ///
    /// # Errors
    /// Propagates fugacity expression errors.
    pub fn rate_expression(&self, ell: &Expr) -> Result<Expr, MarkovError> {
        Ok(&self.current * log_positive(self.fugacity_expression(ell)?) - ell)
    }
}

fn zero_field_polynomial(channels: &[JumpChannel]) -> Vec<Expr> {
    let sum_exits = Expr::add(channels.iter().flat_map(|edge| {
        let (forward, reverse) = edge.rates();
        [forward.clone(), reverse.clone()]
    }));
    let mut coefficients = vec![Expr::integer(0)];
    if channels.len() == 3 {
        // Rooted trees on each of the three two-edge paths.

        coefficients.push(Expr::add((0..3).flat_map(|i| {
            let (u, w) = channels[i].rates();
            let (u_next, w_next) = channels[(i + 1) % 3].rates();
            [u * u_next, u * w_next, w * w_next]
        })));
    }
    coefficients.extend([sum_exits, Expr::integer(1)]);
    coefficients
}

fn evaluate(coefficients: &[Expr], value: &Expr) -> Expr {
    coefficients
        .iter()
        .rev()
        .fold(Expr::integer(0), |sum, term| sum * value + term)
}

fn derivative(coefficients: &[Expr]) -> Vec<Expr> {
    coefficients
        .iter()
        .enumerate()
        .skip(1)
        .map(|(degree, c)| Expr::integer(degree) * c)
        .collect()
}

fn polynomial_square(coefficients: &[Expr]) -> Vec<Expr> {
    let mut terms = vec![Vec::new(); 2 * coefficients.len() - 1];
    for (i, a) in coefficients.iter().enumerate() {
        for (j, b) in coefficients.iter().enumerate() {
            terms[i + j].push(a * b);
        }
    }
    terms.into_iter().map(Expr::add).collect()
}

fn guard_fugacity(fugacity: &Expr) -> Result<Expr, MarkovError> {
    if fugacity
        .as_rational()
        .is_some_and(|value| !value.is_positive())
    {
        return Err(MarkovError::NonPositiveFugacity);
    }
    Ok(positive_guard(fugacity.clone()))
}

fn square_root(value: Expr) -> Result<Expr, ExprError> {
    Expr::pow_rational(value, BigRational::new(1.into(), 2.into()))
}

fn half(value: &Expr) -> Expr {
    value * Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()))
}
