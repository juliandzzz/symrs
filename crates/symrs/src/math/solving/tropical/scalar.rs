use std::ops::{Add, AddAssign, Mul, MulAssign};

use num_rational::BigRational;
use num_traits::Zero;

/// An exact tropical scalar, using min when `MAX` is false and max otherwise.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Tropical<const MAX: bool> {
    Finite(BigRational),
    /// The additive identity: +∞ for min-plus, −∞ for max-plus.
    #[default]
    Infinity,
}

pub type TropicalMin = Tropical<false>;
pub type TropicalMax = Tropical<true>;

impl<const MAX: bool> Tropical<MAX> {
    /// The multiplicative identity (ordinary zero).
    #[must_use]
    pub fn one() -> Self {
        Self::Finite(BigRational::zero())
    }

    #[must_use]
    pub const fn as_finite(&self) -> Option<&BigRational> {
        match self {
            Self::Finite(value) => Some(value),
            Self::Infinity => None,
        }
    }
}

impl<const MAX: bool> From<BigRational> for Tropical<MAX> {
    fn from(value: BigRational) -> Self {
        Self::Finite(value)
    }
}

impl<const MAX: bool> Add<&Tropical<MAX>> for &Tropical<MAX> {
    type Output = Tropical<MAX>;

    fn add(self, rhs: &Tropical<MAX>) -> Self::Output {
        match (self.as_finite(), rhs.as_finite()) {
            (Some(a), Some(b)) if prefers::<MAX>(b, a) => rhs.clone(),
            (Some(_), _) => self.clone(),
            (None, _) => rhs.clone(),
        }
    }
}

impl<const MAX: bool> Add for Tropical<MAX> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        match (self.as_finite(), rhs.as_finite()) {
            (Some(a), Some(b)) if prefers::<MAX>(b, a) => rhs,
            (Some(_), _) => self,
            (None, _) => rhs,
        }
    }
}

impl<const MAX: bool> AddAssign<&Self> for Tropical<MAX> {
    fn add_assign(&mut self, rhs: &Self) {
        if let Some(b) = rhs.as_finite()
            && self.as_finite().is_none_or(|a| prefers::<MAX>(b, a))
        {
            *self = rhs.clone();
        }
    }
}

impl<const MAX: bool> Mul<&Tropical<MAX>> for &Tropical<MAX> {
    type Output = Tropical<MAX>;

    fn mul(self, rhs: &Tropical<MAX>) -> Self::Output {
        match (self.as_finite(), rhs.as_finite()) {
            (Some(a), Some(b)) => Tropical::Finite(a.add(b)),
            _ => Tropical::Infinity,
        }
    }
}

impl<const MAX: bool> Mul for Tropical<MAX> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        &self * &rhs
    }
}

impl<const MAX: bool> MulAssign<&Self> for Tropical<MAX> {
    fn mul_assign(&mut self, rhs: &Self) {
        *self = &*self * rhs;
    }
}

pub(super) fn prefers<const MAX: bool>(candidate: &BigRational, current: &BigRational) -> bool {
    if MAX {
        candidate > current
    } else {
        candidate < current
    }
}

pub(super) fn orient<const MAX: bool>(value: BigRational) -> BigRational {
    if MAX { -value } else { value }
}
