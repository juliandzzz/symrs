//! Arithmetic syntax for exact, canonical expressions.

use std::iter::{Product, Sum};
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::expr::{Expr, ExprError};

impl Expr {
    /// Raises this expression to an exact integer power, with the same domain
    /// conditions and errors as [`Expr::pow`].
    pub fn pow_i64(&self, exponent: i64) -> Result<Self, ExprError> {
        Expr::pow(self.clone(), exponent)
    }

    /// Divides by `rhs` exactly, retaining the nonzero condition even if
    /// cancellation removes the denominator.
    ///
    /// # Errors
    /// Returns [`ExprError::UndefinedZeroPower`] for a zero denominator.
    pub fn div(&self, rhs: &Self) -> Result<Self, ExprError> {
        Ok(Expr::mul([self.clone(), rhs.pow_i64(-1)?]))
    }
}

macro_rules! impl_binary_op {
    ($trait:ident, $method:ident, |$left:ident, $right:ident| $body:expr) => {
        impl $trait for Expr {
            type Output = Expr;

            fn $method(self, rhs: Expr) -> Expr {
                let ($left, $right) = (self, rhs);
                $body
            }
        }

        impl $trait<&Expr> for Expr {
            type Output = Expr;

            fn $method(self, rhs: &Expr) -> Expr {
                $trait::$method(self, rhs.clone())
            }
        }

        impl $trait<Expr> for &Expr {
            type Output = Expr;

            fn $method(self, rhs: Expr) -> Expr {
                $trait::$method(self.clone(), rhs)
            }
        }

        impl $trait for &Expr {
            type Output = Expr;

            fn $method(self, rhs: &Expr) -> Expr {
                $trait::$method(self.clone(), rhs.clone())
            }
        }

        impl $trait<i64> for Expr {
            type Output = Expr;

            fn $method(self, rhs: i64) -> Expr {
                $trait::$method(self, Expr::integer(rhs))
            }
        }

        impl $trait<i64> for &Expr {
            type Output = Expr;

            fn $method(self, rhs: i64) -> Expr {
                $trait::$method(self, Expr::integer(rhs))
            }
        }

        impl $trait<Expr> for i64 {
            type Output = Expr;

            fn $method(self, rhs: Expr) -> Expr {
                $trait::$method(Expr::integer(self), rhs)
            }
        }

        impl $trait<&Expr> for i64 {
            type Output = Expr;

            fn $method(self, rhs: &Expr) -> Expr {
                $trait::$method(Expr::integer(self), rhs)
            }
        }
    };
}

impl_binary_op!(Add, add, |left, right| Expr::add([left, right]));
impl_binary_op!(Mul, mul, |left, right| Expr::mul([left, right]));
impl_binary_op!(Sub, sub, |left, right| Expr::add([left, Expr::neg(right)]));

impl Neg for Expr {
    type Output = Expr;

    fn neg(self) -> Expr {
        Expr::mul([Expr::integer(-1), self])
    }
}

impl Neg for &Expr {
    type Output = Expr;

    fn neg(self) -> Expr {
        Expr::neg(self.clone())
    }
}

impl Sum<Expr> for Expr {
    fn sum<I: Iterator<Item = Expr>>(iter: I) -> Self {
        Expr::add(iter)
    }
}

impl<'a> Sum<&'a Expr> for Expr {
    fn sum<I: Iterator<Item = &'a Expr>>(iter: I) -> Self {
        Expr::add(iter.cloned())
    }
}

impl Product<Expr> for Expr {
    fn product<I: Iterator<Item = Expr>>(iter: I) -> Self {
        Expr::mul(iter)
    }
}

impl<'a> Product<&'a Expr> for Expr {
    fn product<I: Iterator<Item = &'a Expr>>(iter: I) -> Self {
        Expr::mul(iter.cloned())
    }
}

impl AddAssign<Expr> for Expr {
    fn add_assign(&mut self, rhs: Expr) {
        let lhs = std::mem::replace(self, Expr::integer(0));
        *self = Expr::add([lhs, rhs]);
    }
}

impl AddAssign<&Expr> for Expr {
    fn add_assign(&mut self, rhs: &Expr) {
        *self += rhs.clone();
    }
}

impl AddAssign<i64> for Expr {
    fn add_assign(&mut self, rhs: i64) {
        *self += Expr::integer(rhs);
    }
}

impl SubAssign<Expr> for Expr {
    fn sub_assign(&mut self, rhs: Expr) {
        let lhs = std::mem::replace(self, Expr::integer(0));
        *self = Expr::add([lhs, Expr::neg(rhs)]);
    }
}

impl SubAssign<&Expr> for Expr {
    fn sub_assign(&mut self, rhs: &Expr) {
        *self -= rhs.clone();
    }
}

impl SubAssign<i64> for Expr {
    fn sub_assign(&mut self, rhs: i64) {
        *self -= Expr::integer(rhs);
    }
}

impl MulAssign<Expr> for Expr {
    fn mul_assign(&mut self, rhs: Expr) {
        let lhs = std::mem::replace(self, Expr::integer(1));
        *self = Expr::mul([lhs, rhs]);
    }
}

impl MulAssign<&Expr> for Expr {
    fn mul_assign(&mut self, rhs: &Expr) {
        *self *= rhs.clone();
    }
}

impl MulAssign<i64> for Expr {
    fn mul_assign(&mut self, rhs: i64) {
        *self *= Expr::integer(rhs);
    }
}
