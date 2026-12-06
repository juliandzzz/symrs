use num_rational::BigRational;
use num_traits::Zero;
use symrs::{Expr, ExprView};

use super::TensorError;

/// Coefficients in a tensor sum. Tensor identities are rational-linear, so
/// symbolic coefficients need only support addition and scaling by a rational.
/// In covariant calculus, coefficients are constant parameters; represent a
/// scalar field instead by a rank-zero tensor head.
pub trait TensorCoefficient: sealed::Sealed + Clone {
    #[doc(hidden)]
    fn validate(self) -> Result<Self, TensorError>;
    #[doc(hidden)]
    fn is_zero_coefficient(&self) -> bool;
    #[doc(hidden)]
    fn combine(&mut self, other: Self);
    #[doc(hidden)]
    fn scaled(&self, scale: &BigRational) -> Self;
}

impl TensorCoefficient for BigRational {
    fn validate(self) -> Result<Self, TensorError> {
        let (numerator, denominator) = self.into_raw();
        if denominator.is_zero() {
            return Err(TensorError::ZeroDenominator);
        }
        Ok(BigRational::new(numerator, denominator))
    }

    fn is_zero_coefficient(&self) -> bool {
        Zero::is_zero(self)
    }

    fn combine(&mut self, other: Self) {
        *self += other;
    }

    fn scaled(&self, scale: &BigRational) -> Self {
        self * scale
    }
}

impl TensorCoefficient for Expr {
    fn validate(self) -> Result<Self, TensorError> {
        if !self.domain_conditions().is_empty() {
            return Err(TensorError::ConditionalCoefficient);
        }
        Ok(self)
    }

    fn is_zero_coefficient(&self) -> bool {
        self.is_zero()
    }

    fn combine(&mut self, other: Self) {
        *self = Expr::add([self.clone(), other]);
    }

    fn scaled(&self, scale: &BigRational) -> Self {
        match self.view() {
            ExprView::Add(terms) => Expr::add(terms.iter().map(|term| term.scaled(scale))),
            _ => Expr::mul([Expr::from_normalized_rational(scale.clone()), self.clone()]),
        }
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::BigRational {}
    impl Sealed for super::Expr {}
}
