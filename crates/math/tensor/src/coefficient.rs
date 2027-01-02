use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::{DomainCondition, Expr, ExprView};

use super::TensorError;

/// Coefficients in a tensor sum. Tensor identities are rational-linear, so
/// symbolic coefficients need only support addition and scaling by a rational.
/// In covariant calculus, coefficients are constant parameters; represent a
/// scalar field instead by a rank-zero tensor head.
pub trait TensorCoefficient: sealed::Sealed + Clone {
    #[doc(hidden)]
    fn validate(self) -> Result<Self, TensorError>;
    #[doc(hidden)]
    fn coefficient_conditions(&self) -> &[DomainCondition] {
        &[]
    }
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
        Ok(self)
    }

    fn coefficient_conditions(&self) -> &[DomainCondition] {
        self.domain_conditions()
    }

    fn is_zero_coefficient(&self) -> bool {
        self.is_zero()
    }

    fn combine(&mut self, other: Self) {
        *self = Expr::add([self.clone(), other]);
    }

    fn scaled(&self, scale: &BigRational) -> Self {
        if scale.is_one() {
            return self.clone();
        }
        match self.view() {
            ExprView::Add(terms) => Expr::add(terms.iter().map(|term| term.scaled(scale)))
                .with_conditions(self.domain_conditions().iter().cloned()),
            _ => Expr::mul([Expr::from_normalized_rational(scale.clone()), self.clone()]),
        }
    }
}

pub(super) mod sealed {
    pub trait Sealed {}
    impl Sealed for super::BigRational {}
    impl Sealed for super::Expr {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Index, Sign, SignedPermutation, TensorFactor, TensorHead, TensorProduct, TensorSum,
        Variance,
    };

    #[test]
    fn reciprocal_keeps_its_domain_after_cancellation() {
        let denominator = Expr::add([Expr::symbol("d"), Expr::integer(-2)]);
        let reciprocal = Expr::pow(denominator.clone(), -1).unwrap();
        let scalar = TensorProduct::new(Vec::new()).unwrap();
        let sum = TensorSum::new([
            (reciprocal.clone(), scalar.clone()),
            (Expr::mul([Expr::integer(-1), reciprocal]), scalar),
        ])
        .unwrap();
        let zero = sum.canonicalize().unwrap();
        assert!(zero.is_zero());
        assert_eq!(
            zero.domain_conditions(),
            &[DomainCondition::NonZero(denominator)]
        );
        assert_eq!(zero.canonicalize().unwrap(), zero);
        assert_ne!(zero, TensorSum::default());
    }

    #[test]
    fn discarded_zero_coefficients_restrict_the_sum() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let a = Expr::pow(x, -1).unwrap();
        let b = Expr::pow(y, -1).unwrap();
        let zero = Expr::mul([Expr::integer(0), a.clone()]);
        let expected = Expr::add([a, b.clone()]);
        let scalar = TensorProduct::new(Vec::new()).unwrap();
        let sum = TensorSum::new([
            (zero.clone(), scalar.clone()),
            (zero, scalar.clone()),
            (b, scalar),
        ])
        .unwrap();
        assert_eq!(sum.terms().len(), 1);
        assert_eq!(sum.domain_conditions(), expected.domain_conditions());
        assert_eq!(
            sum.canonicalize().unwrap().domain_conditions(),
            expected.domain_conditions()
        );
    }

    #[test]
    fn antisymmetry_preserves_a_guard_on_an_entire_additive_coefficient() {
        let guard = DomainCondition::NonZero(Expr::symbol("d"));
        let x = Expr::symbol("x");
        let weight = Expr::add([x.clone(), Expr::integer(1)]).with_domain_condition(guard.clone());
        let swap = SignedPermutation::new(vec![1, 0], Sign::Negative).unwrap();
        let head = TensorHead::new("A", vec![Variance::Covariant; 2], vec![swap]).unwrap();
        let factor =
            TensorFactor::new(head, vec![Index::covariant("b"), Index::covariant("a")]).unwrap();
        let sum = TensorSum::new([(weight, TensorProduct::new(vec![factor]).unwrap())]).unwrap();
        let reduced = sum.canonicalize().unwrap();
        let expected = Expr::add([Expr::mul([Expr::integer(-1), x]), Expr::integer(-1)])
            .with_domain_condition(guard);
        assert_eq!(reduced.terms().next().unwrap().0, &expected);
        assert_eq!(reduced.domain_conditions(), expected.domain_conditions());
    }
}
