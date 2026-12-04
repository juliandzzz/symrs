use num_rational::BigRational;
use num_traits::Zero;

use crate::Zp64;

pub(super) trait Field: Copy + Sync {
    type Coefficient: Clone + Send + Sync;

    fn image(self, value: &BigRational) -> Option<Self::Coefficient>;
    fn is_zero(self, value: &Self::Coefficient) -> bool;
    fn multiply(self, a: &Self::Coefficient, b: &Self::Coefficient) -> Self::Coefficient;
    fn subtract_product(
        self,
        a: Option<Self::Coefficient>,
        b: &Self::Coefficient,
        c: &Self::Coefficient,
    ) -> Self::Coefficient;
    fn inverse(self, value: &Self::Coefficient) -> Self::Coefficient;
    fn bits(self, value: &Self::Coefficient) -> u64;
}

impl Field for Zp64 {
    type Coefficient = u64;

    fn image(self, value: &BigRational) -> Option<u64> {
        self.div(
            self.reduce_bigint(value.numer()),
            self.reduce_bigint(value.denom()),
        )
    }

    fn is_zero(self, value: &u64) -> bool {
        *value == 0
    }

    fn multiply(self, a: &u64, b: &u64) -> u64 {
        self.mul(*a, *b)
    }

    fn subtract_product(self, a: Option<u64>, b: &u64, c: &u64) -> u64 {
        self.sub(a.unwrap_or(0), self.mul(*b, *c))
    }

    fn inverse(self, value: &u64) -> u64 {
        self.inv(*value).expect("nonzero field pivot")
    }

    fn bits(self, _: &u64) -> u64 {
        0
    }
}

#[derive(Clone, Copy)]
pub(super) struct RationalField;

impl Field for RationalField {
    type Coefficient = BigRational;

    fn image(self, value: &BigRational) -> Option<BigRational> {
        Some(value.clone())
    }

    fn is_zero(self, value: &BigRational) -> bool {
        value.is_zero()
    }

    fn multiply(self, a: &BigRational, b: &BigRational) -> BigRational {
        a * b
    }

    fn subtract_product(
        self,
        a: Option<BigRational>,
        b: &BigRational,
        c: &BigRational,
    ) -> BigRational {
        let product = b * c;
        a.map_or_else(|| -&product, |a| a - &product)
    }

    fn inverse(self, value: &BigRational) -> BigRational {
        value.recip()
    }

    fn bits(self, value: &BigRational) -> u64 {
        value.numer().bits().max(value.denom().bits())
    }
}
