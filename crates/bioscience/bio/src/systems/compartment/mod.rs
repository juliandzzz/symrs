//! Exact linear compartment and effect models with a calibrated central input.
//!
//! The input enters the central state with coefficient one, and Laplace transfers
//! assume zero initial conditions. Rates and gains in realizations may be symbolic;
//! the positivity assumptions below apply to identifiability, not to the underlying
//! linear equations. [`StateSpace::transfer_matrix`] retains resolvent and parameter
//! domain conditions even if a pole cancels in an algebraic transfer entry.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::{Expr, ExprError, Polynomial, RationalFunction, Symbol, SymbolicExprMatrix, ln};
use symrs_control::{ControlError, state_space::StateSpace};
use thiserror::Error;

/// Parameters of a two-compartment model with independent losses and exchange.
/// A state records the amount in its compartment; exchange therefore contributes
/// the same amount with opposite signs in the two state equations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TwoCompartment {
    /// First-order loss from the central state.
    pub central_loss: Expr,
    /// First-order loss from the peripheral state.
    pub peripheral_loss: Expr,
    /// First-order exchange from central to peripheral.
    pub central_to_peripheral: Expr,
    /// First-order exchange from peripheral to central.
    pub peripheral_to_central: Expr,
    /// Multiplier from central amount to the sole output.
    pub gain: Expr,
}

/// All strictly positive two-compartment parameters for one central transfer.
///
/// Write `p = central_loss + central_to_peripheral`,
/// `q = peripheral_loss + peripheral_to_central` and
/// `r = central_to_peripheral * peripheral_to_central`. Eliminating the peripheral
/// state from the two Laplace equations gives
/// `H(s) = gain * (s + q) / (s² + (p + q)*s + p*q - r)`.
/// The denominator at `-q` is `-r`, so for positive exchange there is no
/// pole-zero cancellation. Consequently, the reduced monic transfer uniquely
/// determines `gain`, `p`, `q`, and `r`, but not the individual rates.
///
/// Choosing `t = central_to_peripheral` fixes the other three rates to
/// `p - t` (central loss), `r/t` (return exchange), and `q - r/t` (peripheral
/// loss). These are positive exactly when `r/q < t < p`; substitution recovers
/// the original transfer for every such `t`. This proves the fiber description
/// over positive reals. The executable interface uses exact rationals.
///
/// At `r = 0` a factor cancels and the reduced transfer no longer determines
/// `q`; at zero gain no rates are visible. With positive exchange but no losses
/// the denominator has zero constant term and the strict-positive fiber is empty.
#[derive(Clone, Debug)]
pub struct PositiveTwoCompartmentFiber {
    gain: BigRational,
    central_total: BigRational,
    peripheral_total: BigRational,
    exchange_product: BigRational,
    lower_exchange: BigRational,
}

/// Errors in the exact positive-fiber inverse.
#[derive(Clone, Debug, Eq, PartialEq, Error)]
#[non_exhaustive]
pub enum FiberError {
    /// An exact ratio supplied with a zero denominator.
    #[error("a rational value has a zero denominator")]
    InvalidRational,
    /// The coefficients cannot come from a strictly positive realization.
    #[error("the monic transfer coefficients do not admit a strictly positive realization")]
    NoPositiveRealization,
    /// The free exchange rate is outside the open interval of the inverse.
    #[error("central-to-peripheral exchange is outside the positive fiber")]
    ExchangeOutsideFiber,
}

/// Area and terminal half-life of a stable, strictly proper scalar impulse response.
#[derive(Clone, Debug)]
pub struct CentralImpulseMetrics {
    auc: BigRational,
    terminal_time_constant: Option<Expr>,
}

/// Errors in exact impulse-response metrics.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ImpulseMetricsError {
    /// A transfer with an unresolved coefficient or the wrong Laplace variable.
    #[error("the transfer must have rational coefficients in the supplied Laplace variable")]
    NonSpecializedTransfer,
    /// A nonzero transfer that is not strictly proper of order one or two.
    #[error("the transfer must be zero or strictly proper of order one or two")]
    UnsupportedTransfer,
    /// At least one observable mode is nondecaying or growing.
    #[error("the reduced transfer must have strictly stable poles")]
    NonDecayingMode,
    /// Failure to construct an exact root expression.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Realizes `x′ = u - elimination*x`, `y = gain*x`.
///
/// # Errors
/// Propagates matrix construction errors from symbolic resource limits.
pub fn one_compartment(elimination: Expr, gain: Expr) -> Result<StateSpace, ControlError> {
    central_input_realization([[negate(elimination)]], [[gain]])
}

/// Adds a non-feedback effect state `z′ = equilibration*(gain*x - z)`
/// to the one-compartment model. Outputs are `[gain*x, z]`, in that order.
/// The effect state is a readout lag, not a second amount compartment.
///
/// # Errors
/// Propagates matrix construction errors from symbolic resource limits.
pub fn one_compartment_with_effect(
    elimination: Expr,
    gain: Expr,
    equilibration: Expr,
) -> Result<StateSpace, ControlError> {
    central_input_realization(
        [
            [negate(elimination), Expr::integer(0)],
            [
                Expr::mul([equilibration.clone(), gain.clone()]),
                negate(equilibration),
            ],
        ],
        [
            [gain, Expr::integer(0)],
            [Expr::integer(0), Expr::integer(1)],
        ],
    )
}

impl TwoCompartment {
    /// Realizes the model with input to the central state and output `gain*x_c`.
    ///
    /// # Errors
    /// Propagates matrix construction errors from symbolic resource limits.
    pub fn realization(self) -> Result<StateSpace, ControlError> {
        central_input_realization(
            [
                [
                    negate(Expr::add([
                        self.central_loss,
                        self.central_to_peripheral.clone(),
                    ])),
                    self.peripheral_to_central.clone(),
                ],
                [
                    self.central_to_peripheral,
                    negate(Expr::add([
                        self.peripheral_loss,
                        self.peripheral_to_central,
                    ])),
                ],
            ],
            [[self.gain, Expr::integer(0)]],
        )
    }
}

impl CentralImpulseMetrics {
    /// Computes unit-impulse metrics from a fully specialized scalar Laplace transfer.
    ///
    /// The area is `H(0)`, the time integral of the impulse response. Metrics use
    /// only poles of the reduced transfer: canceled internal modes are invisible,
    /// even if the state-space resolvent excludes their frequencies. If starting
    /// from a symbolic realization, resolve its parameter conditions before
    /// interpreting its transfer entry in the rational-function field.
    ///
    /// # Errors
    /// A nonzero transfer must be strictly proper of degree one or two in
    /// `variable`, with rational coefficients and strictly stable poles.
    pub fn from_transfer(
        transfer: &RationalFunction,
        variable: &Symbol,
    ) -> Result<Self, ImpulseMetricsError> {
        if transfer.is_zero() {
            return Ok(Self {
                auc: BigRational::zero(),
                terminal_time_constant: None,
            });
        }
        let [a0, a1, a2] = low_order_coefficients(transfer.denominator(), variable)?;
        let [b0, b1, b2] = low_order_coefficients(transfer.numerator(), variable)?;
        let quadratic = !a2.is_zero();
        if !b2.is_zero() || (!quadratic && (a1.is_zero() || !b1.is_zero())) {
            return Err(ImpulseMetricsError::UnsupportedTransfer);
        }
        // RationalFunction already makes the denominator monic. For degree one
        // a1 is one, and for degree two these are the two Hurwitz inequalities.
        if !a0.is_positive() || !a1.is_positive() {
            return Err(ImpulseMetricsError::NonDecayingMode);
        }
        let auc = b0 / &a0;
        let terminal_time_constant = if quadratic {
            quadratic_time_constant(a0, a1)?
        } else {
            Expr::from_normalized_rational(a0.recip())
        };
        Ok(Self {
            auc,
            terminal_time_constant: Some(terminal_time_constant),
        })
    }

    /// Returns the exact signed area under the impulse response.
    #[must_use]
    pub fn auc(&self) -> &BigRational {
        &self.auc
    }

    /// Returns `ln(2) / −max(Re(pole))`, or `None` for zero output.
    /// For a first-order response with pole `−k`, `ln(2)/k` is also the time
    /// from the initial output to half its value. For a repeated pole `−k`,
    /// a term `t*exp(−k*t)` may also be present; for complex poles the formula
    /// describes the exponential envelope, not halving of the oscillating output.
    #[must_use]
    pub fn terminal_half_life(&self) -> Option<Expr> {
        self.terminal_time_constant
            .as_ref()
            .map(|scale| Expr::mul([scale.clone(), ln(Expr::integer(2))]))
    }
}

impl PositiveTwoCompartmentFiber {
    /// Inverts the reduced transfer `(b1*s + b0)/(s² + a1*s + a0)`.
    /// Pass `[b1, b0]` and `[a1, a0]` in descending order; the denominator
    /// leading coefficient is implicitly one.
    ///
    /// # Errors
    /// A zero ratio denominator is rejected. Otherwise the positive fiber
    /// exists exactly when `b1 > 0`, `q = b0/b1 > 0`, `p = a1 - q > 0`,
    /// and `0 < a0 < p*q`.
    pub fn from_monic_coefficients(
        numerator: [BigRational; 2],
        denominator_tail: [BigRational; 2],
    ) -> Result<Self, FiberError> {
        let [b1, b0] = numerator;
        let [a1, a0] = denominator_tail;
        let gain = normalize_ratio(b1)?;
        let b0 = normalize_ratio(b0)?;
        let a1 = normalize_ratio(a1)?;
        let a0 = normalize_ratio(a0)?;
        if !gain.is_positive() {
            return Err(FiberError::NoPositiveRealization);
        }
        let peripheral_total = b0 / &gain;
        let central_total = a1 - &peripheral_total;
        let exchange_product = &central_total * &peripheral_total - &a0;
        if !peripheral_total.is_positive()
            || !central_total.is_positive()
            || !a0.is_positive()
            || !exchange_product.is_positive()
        {
            return Err(FiberError::NoPositiveRealization);
        }
        let lower_exchange = &exchange_product / &peripheral_total;
        Ok(Self {
            gain,
            central_total,
            peripheral_total,
            exchange_product,
            lower_exchange,
        })
    }

    /// Strict lower and upper bounds on the free central-to-peripheral exchange.
    #[must_use]
    pub fn forward_exchange_bounds(&self) -> (&BigRational, &BigRational) {
        (&self.lower_exchange, &self.central_total)
    }

    /// Recovers the unique parameter tuple for the given forward exchange rate.
    ///
    /// # Errors
    /// Rejects a zero ratio denominator or any rate outside the open interval
    /// returned by [`Self::forward_exchange_bounds`].
    pub fn at(&self, forward_exchange: BigRational) -> Result<TwoCompartment, FiberError> {
        let forward = normalize_ratio(forward_exchange)?;
        if forward <= self.lower_exchange || forward >= self.central_total {
            return Err(FiberError::ExchangeOutsideFiber);
        }
        Ok(self.parameters(&forward))
    }

    /// Recovers the unique realization with zero peripheral loss and positive
    /// central loss, exchange rates, and gain. This is the lower endpoint of the
    /// fiber, excluded from its strictly positive interior.
    #[must_use]
    pub fn without_peripheral_loss(&self) -> TwoCompartment {
        self.parameters(&self.lower_exchange)
    }

    fn parameters(&self, forward: &BigRational) -> TwoCompartment {
        let backward = &self.exchange_product / forward;
        let exact = Expr::from_normalized_rational;
        TwoCompartment {
            central_loss: exact(&self.central_total - forward),
            peripheral_loss: exact(&self.peripheral_total - &backward),
            central_to_peripheral: exact(forward.clone()),
            peripheral_to_central: exact(backward),
            gain: exact(self.gain.clone()),
        }
    }
}

fn low_order_coefficients(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> Result<[BigRational; 3], ImpulseMetricsError> {
    if polynomial
        .variables()
        .iter()
        .any(|symbol| symbol != variable)
    {
        return Err(ImpulseMetricsError::NonSpecializedTransfer);
    }
    let mut coefficients = std::array::from_fn(|_| BigRational::zero());
    for (degrees, coefficient) in polynomial.terms() {
        let degree = degrees.first().copied().unwrap_or(0) as usize;
        *coefficients
            .get_mut(degree)
            .ok_or(ImpulseMetricsError::UnsupportedTransfer)? = coefficient.clone();
    }
    Ok(coefficients)
}

fn quadratic_time_constant(a0: BigRational, a1: BigRational) -> Result<Expr, ExprError> {
    let center = a1 / BigInt::from(2);
    let discriminant = &center * &center - &a0;
    let exact = Expr::from_normalized_rational;
    if !discriminant.is_positive() {
        return Ok(exact(center.recip()));
    }
    let gap = Expr::pow_rational(exact(discriminant), BigRational::new(1.into(), 2.into()))?;
    // Rationalize the reciprocal of the positive slow decay rate.
    Ok(Expr::mul([
        exact(a0.recip()),
        Expr::add([exact(center), gap]),
    ]))
}

fn central_input_realization<const N: usize, const P: usize>(
    dynamics: [[Expr; N]; N],
    readout: [[Expr; N]; P],
) -> Result<StateSpace, ControlError> {
    StateSpace::new(
        SymbolicExprMatrix::from_rows(dynamics.into_iter().map(Vec::from).collect())?,
        SymbolicExprMatrix::from_triplets(N, 1, [(0, 0, Expr::integer(1))])?,
        SymbolicExprMatrix::from_rows(readout.into_iter().map(Vec::from).collect())?,
        SymbolicExprMatrix::zeros(P, 1)?,
    )
}

fn negate(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

fn normalize_ratio(value: BigRational) -> Result<BigRational, FiberError> {
    let (numerator, denominator) = value.into_raw();
    if denominator.is_zero() {
        return Err(FiberError::InvalidRational);
    }
    Ok(BigRational::new(numerator, denominator))
}

#[cfg(test)]
mod tests;
