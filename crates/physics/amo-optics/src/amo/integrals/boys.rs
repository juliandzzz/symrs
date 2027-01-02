use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::Expr;

use super::IntegralError;
use super::pair::{decay_expr, exact, rational, square_root};

/// Maximum order of the Boys function supported by the exact and numerical APIs.
pub const MAX_BOYS_ORDER: u16 = 256;

/// Constructs the exact Boys function F_m(t) = ∫₀¹ u²ᵐ exp(−t u²) du.
///
/// Zero arguments give `1/(2m+1)` exactly. Positive rationals give an
/// error-function form. Other arguments use the entire confluent
/// hypergeometric form, which has no removable pole at `t = 0`.
///
/// # Errors
/// Rejects excess order or propagates an exact expression construction error.
pub fn boys_expr(order: u16, argument: Expr) -> Result<Expr, IntegralError> {
    check_order(order)?;
    if let Some(t) = argument.as_rational()
        && !t.is_negative()
    {
        let forms = BoysForm::ladder(order, t);
        return Ok(forms[usize::from(order)]
            .to_expr(t)?
            .with_conditions(argument.domain_conditions().iter().cloned()));
    }
    let twice_order = 2 * i64::from(order);
    let hypergeom = symrs::math::hypergeometric_pfq(
        &[exact(rational(twice_order + 1, 2))],
        &[exact(rational(twice_order + 3, 2))],
        Expr::mul([Expr::integer(-1), argument]),
    )?;
    Ok(Expr::mul([exact(rational(1, twice_order + 1)), hypergeom]))
}

/// Constructs the exact derivative dF_m(t)/dt = −F_{m+1}(t).
///
/// # Errors
/// Rejects excess successor order or propagates an exact expression construction error.
pub fn boys_derivative(order: u16, argument: Expr) -> Result<Expr, IntegralError> {
    check_order(order)?;
    Ok(Expr::mul([
        Expr::integer(-1),
        boys_expr(order + 1, argument)?,
    ]))
}

/// Constructs `(2m+1) F_m(t) − exp(−t)`, equal to `2t F_{m+1}(t)`.
///
/// The undivided integration-by-parts recurrence is also valid at zero.
///
/// # Errors
/// Rejects excess order or propagates an exact expression construction error.
pub fn boys_recurrence_rhs(order: u16, argument: Expr) -> Result<Expr, IntegralError> {
    let decay = if argument.as_rational().is_some_and(Zero::is_zero) {
        Expr::integer(1).with_conditions(argument.domain_conditions().iter().cloned())
    } else {
        symrs::exp(Expr::mul([Expr::integer(-1), argument.clone()]))
    };
    Ok(Expr::add([
        Expr::mul([
            Expr::integer(2 * u32::from(order) + 1),
            boys_expr(order, argument)?,
        ]),
        Expr::mul([Expr::integer(-1), decay]),
    ]))
}

/// Evaluates the Boys function for a finite nonnegative argument.
///
/// # Errors
/// Rejects excess order or a nonfinite or negative argument.
pub fn boys_f64(order: u16, argument: f64) -> Result<f64, IntegralError> {
    let table = boys_table_f64(order, argument)?;
    Ok(table[usize::from(order)])
}

/// Evaluates F_0(t) through F_max_order(t), in ascending order.
///
/// A positive series seeds downward recurrence through the `t ≈ max_order` crossover;
/// otherwise an error-function seed and upward recurrence are well conditioned.
///
/// # Errors
/// Rejects excess order or a nonfinite or negative argument.
pub fn boys_table_f64(max_order: u16, argument: f64) -> Result<Vec<f64>, IntegralError> {
    check_order(max_order)?;
    if !argument.is_finite() || argument < 0.0 {
        return Err(IntegralError::InvalidBoysArgument);
    }
    let mut values = vec![0.0; usize::from(max_order) + 1];
    let decay = (-argument).exp();
    if argument <= 1.25 * (f64::from(max_order) + 1.0) {
        values[usize::from(max_order)] = positive_series(max_order, argument) * decay;
        for m in (0..max_order).rev() {
            let i = usize::from(m);
            values[i] = (2.0 * argument).mul_add(values[i + 1], decay) / odd(m);
        }
    } else {
        let root = argument.sqrt();
        values[0] = (0.5 * std::f64::consts::PI.sqrt() / root) * symrs::math::eval_erf_f64(root)?;
        for m in 0..max_order {
            let i = usize::from(m);
            values[i + 1] = (0.5 * odd(m).mul_add(values[i], -decay)) / argument;
        }
    }
    Ok(values)
}

// Rational coefficients in the basis [F_0(t), exp(-t)] at one fixed t.
#[derive(Clone)]
pub(super) struct BoysForm {
    f0: BigRational,
    decay: BigRational,
}

impl BoysForm {
    pub(super) fn ladder(order: u16, t: &BigRational) -> Vec<Self> {
        if t.is_zero() {
            return (0..=order)
                .map(|m| Self {
                    f0: rational(1, 2 * i64::from(m) + 1),
                    decay: BigRational::zero(),
                })
                .collect();
        }
        let mut values = Vec::with_capacity(usize::from(order) + 1);
        let mut value = Self {
            f0: BigRational::one(),
            decay: BigRational::zero(),
        };
        let denominator = t * rational(2, 1);
        values.push(value.clone());
        for m in 0..order {
            let factor = rational(2 * i64::from(m) + 1, 1);
            value = Self {
                f0: &factor * value.f0 / &denominator,
                decay: (&factor * value.decay - BigRational::one()) / &denominator,
            };
            values.push(value.clone());
        }
        values
    }

    pub(super) fn zero() -> Self {
        Self {
            f0: BigRational::zero(),
            decay: BigRational::zero(),
        }
    }

    pub(super) fn add_scaled(&mut self, scale: &BigRational, other: &Self) {
        self.f0 += scale * &other.f0;
        self.decay += scale * &other.decay;
    }

    pub(super) fn to_expr(&self, t: &BigRational) -> Result<Expr, IntegralError> {
        if t.is_zero() {
            return Ok(exact(self.f0.clone()));
        }
        let f0 = if self.f0.is_zero() {
            Expr::integer(0)
        } else {
            // t is a positive rational here, so sqrt(t) is a real erf argument.
            // No opaque real-erf predicate needs to survive in the closed form.
            let pi_over_t = Expr::mul([symrs::pi(), exact(t.recip())]);
            Expr::mul([
                exact(&self.f0 * rational(1, 2)),
                square_root(pi_over_t)?,
                Expr::apply("erf", [square_root(exact(t.clone()))?]),
            ])
        };
        Ok(Expr::add([
            f0,
            Expr::mul([exact(self.decay.clone()), decay_expr(t)]),
        ]))
    }
}

fn check_order(order: u16) -> Result<(), IntegralError> {
    if order > MAX_BOYS_ORDER {
        return Err(IntegralError::BoysOrder { order });
    }
    Ok(())
}

fn odd(order: u16) -> f64 {
    2.0 * f64::from(order) + 1.0
}

fn positive_series(order: u16, t: f64) -> f64 {
    // Expand exp(t * (1-u²)) in the defining integral rather than exp(-t*u²).
    // The term ratio decreases; allow a margin past the crossover so the
    // upward recurrence never repeatedly subtracts nearly equal contributions.
    let mut sum = 1.0;
    let mut term = 1.0;
    let first_denominator = f64::from(order) + 1.5;
    let mut denominator = first_denominator;
    loop {
        term *= t / denominator;
        sum += term;
        denominator += 1.0;
        let ratio = t / denominator;
        if term * ratio <= 0.5 * f64::EPSILON * sum * (1.0 - ratio) {
            return sum / odd(order);
        }
    }
}
