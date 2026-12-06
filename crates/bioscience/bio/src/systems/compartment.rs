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
mod tests {
    use std::collections::HashMap;

    use symrs::{DomainCondition, RationalFunction, Symbol};

    use super::*;

    #[test]
    fn one_compartment_and_effect_transfers_match_laplace_equations() {
        let [elimination, gain, effect] = ["k", "g", "e"].map(Expr::symbol);
        let variable = Symbol::new("s");
        let s = field(&Expr::symbol("s"));
        let central = field(&gain)
            .div(&s.add(&field(&elimination)).unwrap())
            .unwrap();
        let effect_output = central
            .mul(&field(&effect))
            .unwrap()
            .div(&s.add(&field(&effect)).unwrap())
            .unwrap();

        let direct = one_compartment(elimination.clone(), gain.clone()).unwrap();
        assert_eq!(direct.dimensions(), (1, 1, 1));
        let direct_transfer = direct.transfer_matrix(&variable).unwrap();
        assert_eq!(field(&direct_transfer.entry(0, 0).unwrap()), central);

        let lagged = one_compartment_with_effect(elimination, gain, effect).unwrap();
        assert_eq!(lagged.dimensions(), (2, 1, 2));
        let lagged_transfer = lagged.transfer_matrix(&variable).unwrap();
        assert_eq!(field(&lagged_transfer.entry(0, 0).unwrap()), central);
        assert_eq!(field(&lagged_transfer.entry(1, 0).unwrap()), effect_output);
    }

    #[test]
    fn symbolic_two_compartment_transfer_matches_expanded_resolvent() {
        let [a, b, c, d, g] = ["a", "b", "c", "d", "g"].map(Expr::symbol);
        let transfer = central_transfer(TwoCompartment {
            central_loss: a.clone(),
            peripheral_loss: d.clone(),
            central_to_peripheral: b.clone(),
            peripheral_to_central: c.clone(),
            gain: g.clone(),
        });
        let s = Expr::symbol("s");
        let numerator = Expr::mul([g, Expr::add([s.clone(), c.clone(), d.clone()])]);
        let denominator = Expr::add([
            Expr::pow(s.clone(), 2).unwrap(),
            Expr::mul([s, Expr::add([a.clone(), b.clone(), c.clone(), d.clone()])]),
            Expr::mul([a.clone(), c]),
            Expr::mul([a, d.clone()]),
            Expr::mul([b, d]),
        ]);
        assert_eq!(
            field(&transfer.entry(0, 0).unwrap()),
            field(&numerator).div(&field(&denominator)).unwrap(),
        );
    }

    #[test]
    fn independent_monic_coefficients_recover_distinct_fiber_points() {
        let fiber = observed_fiber();
        assert_eq!(
            fiber.forward_exchange_bounds(),
            (&ratio(6, 5), &ratio(6, 1))
        );
        let examples = [
            (ratio(2, 1), Expr::integer(4), 2, 3),
            (ratio(3, 1), Expr::integer(3), 3, 2),
            (
                BigRational::new_raw((-6).into(), (-4).into()),
                exact(9, 2),
                1,
                4,
            ),
        ];
        let expected_transfer = observed_transfer();
        for (forward, central, peripheral, backward) in examples {
            let model = fiber.at(forward.clone()).unwrap();
            assert_eq!(model.central_loss, central);
            assert_eq!(model.peripheral_loss, Expr::integer(peripheral));
            assert_eq!(
                model.central_to_peripheral,
                Expr::from_rational(forward).unwrap()
            );
            assert_eq!(model.peripheral_to_central, Expr::integer(backward));
            assert_eq!(model.gain, exact(7, 3));
            let transfer = central_transfer(model);
            assert_eq!(field(&transfer.entry(0, 0).unwrap()), expected_transfer);
            assert!(!has_resolvent_hole(&transfer, -5));
        }
    }

    #[test]
    fn zero_peripheral_loss_is_the_unique_lower_endpoint() {
        let fiber = observed_fiber();
        let model = fiber.without_peripheral_loss();
        assert_eq!(
            model,
            TwoCompartment {
                central_loss: exact(24, 5),
                peripheral_loss: Expr::integer(0),
                central_to_peripheral: exact(6, 5),
                peripheral_to_central: Expr::integer(5),
                gain: exact(7, 3),
            },
        );
        assert_eq!(
            field(&central_transfer(model).entry(0, 0).unwrap()),
            observed_transfer(),
        );
        for rate in [ratio(1, 1), ratio(6, 5), ratio(6, 1), ratio(7, 1)] {
            assert_eq!(
                fiber.at(rate).unwrap_err(),
                FiberError::ExchangeOutsideFiber
            );
        }
    }

    #[test]
    fn incompatible_coefficients_and_malformed_ratios_are_rejected() {
        for (numerator, tail) in [
            ([0, 0], [11, 24]),
            ([1, 0], [11, 24]),
            ([1, 5], [5, 24]),
            ([1, 5], [11, 0]),
            ([1, 5], [11, 30]),
            ([1, 5], [11, 31]),
        ] {
            assert_eq!(
                PositiveTwoCompartmentFiber::from_monic_coefficients(
                    numerator.map(|n| ratio(n, 1)),
                    tail.map(|n| ratio(n, 1)),
                )
                .unwrap_err(),
                FiberError::NoPositiveRealization,
            );
        }
        let invalid = BigRational::new_raw(1.into(), 0.into());
        assert_eq!(
            PositiveTwoCompartmentFiber::from_monic_coefficients(
                [ratio(1, 1), ratio(5, 1)],
                [ratio(11, 1), invalid.clone()],
            )
            .unwrap_err(),
            FiberError::InvalidRational,
        );
        assert_eq!(
            observed_fiber().at(invalid).unwrap_err(),
            FiberError::InvalidRational
        );
    }

    #[test]
    fn zero_return_exchange_hides_peripheral_loss_but_keeps_resolvent_hole() {
        let s = field(&Expr::symbol("s"));
        let expected = field(&Expr::integer(2))
            .div(&s.add(&field(&Expr::integer(7))).unwrap())
            .unwrap();
        for peripheral_loss in [3_i64, 5] {
            let transfer = central_transfer(TwoCompartment {
                central_loss: Expr::integer(3),
                peripheral_loss: Expr::integer(peripheral_loss),
                central_to_peripheral: Expr::integer(4),
                peripheral_to_central: Expr::integer(0),
                gain: Expr::integer(2),
            });
            assert_eq!(field(&transfer.entry(0, 0).unwrap()), expected);
            assert!(has_resolvent_hole(&transfer, -peripheral_loss));
            assert!(!has_resolvent_hole(&transfer, -4));
        }
    }

    #[test]
    fn lossless_exchange_retains_the_zero_mode_and_zero_gain_hides_it() {
        let model = TwoCompartment {
            central_loss: Expr::integer(0),
            peripheral_loss: Expr::integer(0),
            central_to_peripheral: Expr::integer(2),
            peripheral_to_central: Expr::integer(3),
            gain: Expr::integer(1),
        };
        let s = field(&Expr::symbol("s"));
        let transfer = central_transfer(model.clone());
        let expected = s
            .add(&field(&Expr::integer(3)))
            .unwrap()
            .div(&s.mul(&s.add(&field(&Expr::integer(5))).unwrap()).unwrap())
            .unwrap();
        assert_eq!(field(&transfer.entry(0, 0).unwrap()), expected);
        assert!(has_resolvent_hole(&transfer, 0));

        let hidden = central_transfer(TwoCompartment {
            gain: Expr::integer(0),
            ..model
        });
        assert!(hidden.entry(0, 0).unwrap().is_zero());
        assert!(has_resolvent_hole(&hidden, 0));
        assert!(has_resolvent_hole(&hidden, -5));
    }

    #[test]
    fn symbolic_gain_preserves_source_guard_after_cancellation() {
        let parameter = Expr::symbol("g");
        let gain = Expr::mul([parameter.clone(), Expr::pow(parameter.clone(), -1).unwrap()]);
        let transfer = one_compartment(Expr::integer(3), gain)
            .unwrap()
            .transfer_matrix(&Symbol::new("s"))
            .unwrap();
        let expected = field(&Expr::symbol("s"))
            .add(&field(&Expr::integer(3)))
            .unwrap();
        assert_eq!(
            field(&transfer.entry(0, 0).unwrap()),
            expected.reciprocal().unwrap()
        );
        assert!(
            transfer
                .domain_conditions()
                .contains(&DomainCondition::NonZero(parameter))
        );
    }

    #[test]
    fn one_compartment_impulse_area_and_mode_half_life_are_exact() {
        let input_response = one_compartment(exact(3, 2), Expr::integer(4))
            .unwrap()
            .transfer_matrix(&Symbol::new("s"))
            .unwrap();
        let result = metrics(field(&input_response.entry(0, 0).unwrap()));
        // The response is 4 exp(-3 t/2).
        assert_eq!(result.auc(), &ratio(8, 3));
        assert_eq!(result.terminal_half_life(), Some(log2_times(exact(2, 3))));
    }

    #[test]
    fn two_compartment_metrics_match_distinct_exponential_modes() {
        let transfer = central_transfer(TwoCompartment {
            central_loss: Expr::integer(2),
            peripheral_loss: Expr::integer(2),
            central_to_peripheral: Expr::integer(2),
            peripheral_to_central: Expr::integer(2),
            gain: Expr::integer(3),
        });
        let result = metrics(field(&transfer.entry(0, 0).unwrap()));
        // The response is 3/2 (exp(-2t) + exp(-6t)).
        assert_eq!(result.auc(), &ratio(1, 1));
        assert_eq!(result.terminal_half_life(), Some(log2_times(exact(1, 2))));
    }

    #[test]
    fn terminal_half_life_keeps_an_irrational_decay_rate_exact() {
        let transfer = central_transfer(TwoCompartment {
            central_loss: Expr::integer(3),
            peripheral_loss: Expr::integer(1),
            central_to_peripheral: Expr::integer(1),
            peripheral_to_central: Expr::integer(1),
            gain: Expr::integer(2),
        });
        let result = metrics(field(&transfer.entry(0, 0).unwrap()));
        // The characteristic equation is (s + 3)^2 = 2.
        let sqrt_two = Expr::pow_rational(Expr::integer(2), ratio(1, 2)).unwrap();
        let reciprocal_rate = Expr::mul([exact(1, 7), Expr::add([Expr::integer(3), sqrt_two])]);
        assert_eq!(result.auc(), &ratio(4, 7));
        assert_eq!(
            result.terminal_half_life(),
            Some(log2_times(reciprocal_rate))
        );
    }

    #[test]
    fn repeated_effect_pole_keeps_its_exponential_decay_rate() {
        let transfer = one_compartment_with_effect(Expr::integer(3), exact(2, 3), Expr::integer(3))
            .unwrap()
            .transfer_matrix(&Symbol::new("s"))
            .unwrap();
        let result = metrics(field(&transfer.entry(1, 0).unwrap()));
        // The effect response is 2 t exp(-3t), not a pure exponential.
        assert_eq!(result.auc(), &ratio(2, 9));
        assert_eq!(result.terminal_half_life(), Some(log2_times(exact(1, 3))));
    }

    #[test]
    fn complex_mode_half_life_describes_the_envelope() {
        let s = field(&Expr::symbol("s"));
        let shifted = s.add(&RationalFunction::one()).unwrap();
        let transfer = shifted
            .pow(2)
            .unwrap()
            .add(&RationalFunction::from_rational(ratio(4, 1)))
            .unwrap()
            .reciprocal()
            .unwrap();
        let result = metrics(transfer);
        // The response has envelope exp(-t)/2 and angular frequency 2.
        assert_eq!(result.auc(), &ratio(1, 5));
        assert_eq!(result.terminal_half_life(), Some(ln(Expr::integer(2))));
    }

    #[test]
    fn canceled_zero_mode_does_not_make_the_visible_impulse_area_diverge() {
        let transfer = central_transfer(TwoCompartment {
            central_loss: Expr::integer(3),
            peripheral_loss: Expr::integer(0),
            central_to_peripheral: Expr::integer(4),
            peripheral_to_central: Expr::integer(0),
            gain: Expr::integer(2),
        });
        assert!(has_resolvent_hole(&transfer, 0));
        let result = metrics(field(&transfer.entry(0, 0).unwrap()));
        assert_eq!(result.auc(), &ratio(2, 7));
        assert_eq!(result.terminal_half_life(), Some(log2_times(exact(1, 7))));
    }

    #[test]
    fn impulse_metrics_distinguish_zero_output_from_nonintegrable_modes() {
        let zero = metrics(RationalFunction::zero());
        assert!(zero.auc().is_zero());
        assert!(zero.terminal_half_life().is_none());

        let variable = Symbol::new("s");
        let s = field(&Expr::symbol("s"));
        let minus_one = RationalFunction::from_rational(ratio(-1, 1));
        for transfer in [
            s.reciprocal().unwrap(),
            s.add(&minus_one).unwrap().reciprocal().unwrap(),
        ] {
            assert!(matches!(
                CentralImpulseMetrics::from_transfer(&transfer, &variable),
                Err(ImpulseMetricsError::NonDecayingMode),
            ));
        }
        assert!(matches!(
            CentralImpulseMetrics::from_transfer(&RationalFunction::one(), &variable),
            Err(ImpulseMetricsError::UnsupportedTransfer),
        ));
        let parameterized = s
            .add(&field(&Expr::symbol("rate")))
            .unwrap()
            .reciprocal()
            .unwrap();
        assert!(matches!(
            CentralImpulseMetrics::from_transfer(&parameterized, &variable),
            Err(ImpulseMetricsError::NonSpecializedTransfer),
        ));
    }

    fn metrics(transfer: RationalFunction) -> CentralImpulseMetrics {
        CentralImpulseMetrics::from_transfer(&transfer, &Symbol::new("s")).unwrap()
    }

    fn log2_times(scale: Expr) -> Expr {
        Expr::mul([scale, ln(Expr::integer(2))])
    }

    fn observed_fiber() -> PositiveTwoCompartmentFiber {
        PositiveTwoCompartmentFiber::from_monic_coefficients(
            [
                BigRational::new_raw((-14).into(), (-6).into()),
                ratio(35, 3),
            ],
            [ratio(11, 1), ratio(24, 1)],
        )
        .unwrap()
    }

    fn observed_transfer() -> RationalFunction {
        let s = field(&Expr::symbol("s"));
        let numerator = field(&exact(7, 3))
            .mul(&s)
            .unwrap()
            .add(&field(&exact(35, 3)))
            .unwrap();
        let denominator = s
            .mul(&s.add(&field(&Expr::integer(11))).unwrap())
            .unwrap()
            .add(&field(&Expr::integer(24)))
            .unwrap();
        numerator.div(&denominator).unwrap()
    }

    fn central_transfer(model: TwoCompartment) -> SymbolicExprMatrix {
        model
            .realization()
            .unwrap()
            .transfer_matrix(&Symbol::new("s"))
            .unwrap()
    }

    fn has_resolvent_hole(transfer: &SymbolicExprMatrix, s: i64) -> bool {
        let point = HashMap::from([(Symbol::new("s"), ratio(s, 1))]);
        transfer.domain_conditions().iter().any(|condition| {
            let DomainCondition::NonZero(operand) = condition else {
                panic!("a constant-coefficient model has no opaque guards");
            };
            field(operand).evaluate(&point).unwrap().is_zero()
        })
    }

    fn field(expression: &Expr) -> RationalFunction {
        RationalFunction::from_expr_algebraic(expression).unwrap()
    }

    fn exact(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).unwrap()
    }

    fn ratio(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }
}
