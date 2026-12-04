//! Exact elementary and special formal germs.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::rational_function::RationalFunction;
use crate::{Expr, Symbol};

use super::super::ore::DifferentialOreOperator;
use super::closure::quotient_series;
use super::series::HolonomicFunction;
use super::support::{HolonomicError, HolonomicLimits, integer};

impl HolonomicFunction {
    pub fn exp(limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        Self::elementary([(0, 1, 1), (0, 0, -1)], [1], limits)
    }

    pub fn sin(limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        Self::elementary([(0, 2, 1), (0, 0, 1)], [0, 1], limits)
    }

    pub fn cos(limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        Self::elementary([(0, 2, 1), (0, 0, 1)], [1, 0], limits)
    }

    pub fn log_one_plus(limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        Self::elementary([(0, 2, 1), (1, 2, 1), (0, 1, 1)], [0, 1], limits)
    }

    pub fn power_one_plus(
        alpha: BigRational,
        limits: HolonomicLimits,
    ) -> Result<Self, HolonomicError> {
        let one = BigRational::one();
        let operator = DifferentialOreOperator::from_terms([
            (0, 1, one.clone()),
            (1, 1, one.clone()),
            (0, 0, -alpha),
        ])?;
        Self::new(operator, vec![one], limits)
    }

    pub fn bessel_j(index: usize, limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        let count = index.saturating_add(1);
        limits.check_terms(count)?;
        let one = BigRational::one();
        let operator = DifferentialOreOperator::from_terms([
            (2, 2, one.clone()),
            (1, 1, one.clone()),
            (2, 0, one),
            (0, 0, -integer(index).pow(2)),
        ])?;
        let denominator = (1..=index).fold(BigInt::one(), |a, b| a * (2 * b));
        let mut initial = vec![BigRational::zero(); count];
        initial[index] = BigRational::new(BigInt::one(), denominator);
        Self::new(operator, initial, limits)
    }

    /// Returns the exact prefactor and rational germ whose product is `erf(x)`.
    pub fn erf(limits: HolonomicLimits) -> Result<(Expr, Self), HolonomicError> {
        let normalized = Self::elementary([(0, 2, 1), (1, 1, 2)], [0, 1], limits)?;
        let pi = Expr::exact_constant(symrs_core::ExactConstant::Pi);
        let inverse_root = Expr::pow_rational(pi, BigRational::new((-1).into(), 2.into()))
            .expect("pi is positive");
        let prefactor = Expr::mul([Expr::integer(2), inverse_root]);
        Ok((prefactor, normalized))
    }

    pub fn catalan_ogf(limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        Self::elementary(
            [(1, 2, 1), (2, 2, -4), (0, 1, 2), (1, 1, -10), (0, 0, -2)],
            [1],
            limits,
        )
    }

    /// Ordinary generating function of `F_0 = 0, F_1 = 1`.
    pub fn fibonacci_ogf(limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        let x = Symbol::new("x");
        let value = RationalFunction::variable(x.clone());
        let denominator = RationalFunction::one().sub(&value)?.sub(&value.pow(2)?)?;
        Self::rational_ogf(&value.div(&denominator)?, &x, limits)
    }

    /// A reduced rational function which is regular at the origin.
    pub fn rational_ogf(
        value: &RationalFunction,
        variable: &Symbol,
        limits: HolonomicLimits,
    ) -> Result<Self, HolonomicError> {
        let (p, q) = limits.univariate(value, variable)?;
        if q.coefficient(0).is_zero() {
            return Err(HolonomicError::NonOrdinaryPoint);
        }
        let operator = if p.is_zero() {
            DifferentialOreOperator::one()
        } else {
            let derivative = p.derivative().mul(&q).sub(&p.mul(&q.derivative()));
            let leading = p.mul(&q);
            DifferentialOreOperator::from_terms(
                (0..=derivative.degree().unwrap_or(0))
                    .map(|i| (i, 0, -derivative.coefficient(i)))
                    .chain(
                        (0..=leading.degree().expect("nonzero product"))
                            .map(|i| (i, 1, leading.coefficient(i))),
                    ),
            )?
        };
        Self::from_taylor(operator, BigRational::zero(), limits, |count| {
            Ok(quotient_series(&p, &q, count))
        })
    }

    fn elementary<const N: usize, const I: usize>(
        terms: [(usize, usize, i64); N],
        initial: [i64; I],
        limits: HolonomicLimits,
    ) -> Result<Self, HolonomicError> {
        let rational = |n: i64| BigRational::from_integer(n.into());
        let operator =
            DifferentialOreOperator::from_terms(terms.map(|(i, j, c)| (i, j, rational(c))))?;
        Self::new(
            operator,
            initial.into_iter().map(rational).collect(),
            limits,
        )
    }
}
