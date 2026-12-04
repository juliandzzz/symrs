//! Internal exact arithmetic in the basis `1, iκ`, with `κ > 0`.

use num_rational::BigRational;
use num_traits::Zero;
use symrs_core::{ExactConstant, Expr};

use super::exact;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct Coefficient {
    pub(super) re: BigRational,
    pub(super) im_over_kappa: BigRational,
}

impl Coefficient {
    pub(super) fn real(re: BigRational) -> Self {
        Self {
            re,
            im_over_kappa: BigRational::zero(),
        }
    }

    pub(super) fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im_over_kappa.is_zero()
    }

    pub(super) fn add_assign(&mut self, rhs: &Self) {
        self.re += &rhs.re;
        self.im_over_kappa += &rhs.im_over_kappa;
    }

    pub(super) fn scale(&self, factor: &BigRational) -> Self {
        Self {
            re: &self.re * factor,
            im_over_kappa: &self.im_over_kappa * factor,
        }
    }

    pub(super) fn product(&self, rhs: &Self, kappa_squared: &BigRational) -> Self {
        Self {
            re: &self.re * &rhs.re - kappa_squared * &self.im_over_kappa * &rhs.im_over_kappa,
            im_over_kappa: &self.re * &rhs.im_over_kappa + &self.im_over_kappa * &rhs.re,
        }
    }

    pub(super) fn reciprocal(&self, kappa_squared: &BigRational) -> Self {
        let norm = &self.re * &self.re + kappa_squared * &self.im_over_kappa * &self.im_over_kappa;
        Self {
            re: &self.re / &norm,
            im_over_kappa: -(&self.im_over_kappa / norm),
        }
    }

    pub(super) fn to_expr(&self, kappa: &Expr) -> Expr {
        Expr::add([
            exact(self.re.clone()),
            Expr::mul([
                exact(self.im_over_kappa.clone()),
                kappa.clone(),
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
            ]),
        ])
    }
}
