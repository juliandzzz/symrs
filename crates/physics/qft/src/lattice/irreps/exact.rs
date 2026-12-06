//! Exact coefficients in Q(sqrt(2), i), in the basis (1, sqrt(2), i, i sqrt(2)).

use std::ops::{Add, AddAssign, Mul, Sub};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs_core::{ExactConstant, Expr};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Exact([BigRational; 4]);

impl Exact {
    pub(super) fn integer(value: impl Into<BigInt>) -> Self {
        Self::term(0, value, 1)
    }

    pub(super) fn term(basis: usize, numerator: impl Into<BigInt>, denominator: i64) -> Self {
        let mut result = Self::default();
        result.0[basis] = BigRational::new(numerator.into(), denominator.into());
        result
    }

    pub(super) fn is_zero(&self) -> bool {
        self.0.iter().all(Zero::is_zero)
    }

    pub(super) fn conjugate(&self) -> Self {
        let [a, b, c, d] = &self.0;
        Self([a.clone(), b.clone(), -c, -d])
    }

    pub(super) fn scale(&self, numerator: impl Into<BigInt>, denominator: i64) -> Self {
        let factor = BigRational::new(numerator.into(), denominator.into());
        Self(self.0.each_ref().map(|coefficient| coefficient * &factor))
    }

    pub(super) fn as_u64(&self) -> Option<u64> {
        let [constant, radicals @ ..] = &self.0;
        if constant.is_integer() && radicals.iter().all(Zero::is_zero) {
            constant.to_integer().to_u64()
        } else {
            None
        }
    }

    pub(super) fn into_expr(self) -> Expr {
        let sqrt_two = symrs::sqrt(Expr::integer(2));
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let basis = [
            Expr::integer(1),
            sqrt_two.clone(),
            i.clone(),
            Expr::mul([sqrt_two, i]),
        ];
        Expr::add(
            self.0
                .into_iter()
                .zip(basis)
                .filter_map(|(coefficient, b)| {
                    (!coefficient.is_zero())
                        .then(|| Expr::mul([Expr::from_normalized_rational(coefficient), b]))
                }),
        )
    }
}

impl Add for Exact {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self {
        self += rhs;
        self
    }
}

impl AddAssign<Self> for Exact {
    fn add_assign(&mut self, rhs: Self) {
        for (lhs, rhs) in self.0.iter_mut().zip(rhs.0) {
            *lhs += rhs;
        }
    }
}

impl Sub for Exact {
    type Output = Self;

    fn sub(mut self, rhs: Self) -> Self {
        for (lhs, rhs) in self.0.iter_mut().zip(rhs.0) {
            *lhs -= rhs;
        }
        self
    }
}

impl Mul for &Exact {
    type Output = Exact;

    fn mul(self, rhs: Self) -> Self::Output {
        let mut product = Exact::default();
        for (i, a) in self.0.iter().enumerate().filter(|(_, a)| !a.is_zero()) {
            for (j, b) in rhs.0.iter().enumerate().filter(|(_, b)| !b.is_zero()) {
                let mut term = a * b;
                if i & j & 1 != 0 {
                    term *= BigInt::from(2);
                }
                if i & j & 2 != 0 {
                    term = -term;
                }
                product.0[i ^ j] += term;
            }
        }
        product
    }
}
