use num_rational::BigRational;
use symrs::math::special::elliptic::complete_elliptic_k;
use symrs_algebra::RationalFunction;
use symrs_core::{Expr, Symbol};

use super::super::de_system::derivative_rational;
use super::{EllipticError, PicardFuchsOperator, Result, scalar};

/// Legendre reduction of `y² = (x-a)(x-b)(x-c)(x-d)`.
///
/// For real `a < b < c < d`, use the period pair `2K(m)/√D` and
/// `2K(1-m)/√D`, with the positive root of `D`. Here `K(m)` takes the
/// elliptic *parameter*, not its square root. The first is the integral from
/// `b` to `c`; closed cycles may introduce a factor of two or `i`.
/// Elsewhere these formulas specify analytic continuations with consistent branches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuarticPeriods {
    variable: Symbol,
    parameter: RationalFunction,
    radicand: RationalFunction,
}

impl QuarticPeriods {
    pub fn new(variable: Symbol, roots: [RationalFunction; 4]) -> Result<Self> {
        for (index, root) in roots.iter().enumerate() {
            if roots[..index].contains(root) {
                return Err(EllipticError::CollidingRoots);
            }
        }
        let [a, b, c, d] = roots;
        let radicand = c.sub(&a)?.mul(&d.sub(&b)?)?;
        let parameter = c.sub(&b)?.mul(&d.sub(&a)?)?.div(&radicand)?;
        Ok(Self {
            variable,
            parameter,
            radicand,
        })
    }

    pub fn parameter(&self) -> &RationalFunction {
        &self.parameter
    }

    pub fn radicand(&self) -> &RationalFunction {
        &self.radicand
    }

    /// Returns the two exact complete elliptic period expressions on the real branch.
    pub fn complete_periods(&self) -> Result<[Expr; 2]> {
        let prefactor = Expr::mul([
            Expr::integer(2),
            Expr::pow_rational(
                self.radicand.to_expr()?,
                BigRational::new((-1).into(), 2.into()),
            )?,
        ]);
        let first = complete_elliptic_k(self.parameter.to_expr()?)?;
        let second = complete_elliptic_k(scalar(1).sub(&self.parameter)?.to_expr()?)?;
        Ok([
            Expr::mul([prefactor.clone(), first]),
            Expr::mul([prefactor, second]),
        ])
    }

    /// Pulls back the Legendre hypergeometric operator and conjugates by `√D`.
    pub fn operator(&self) -> Result<PicardFuchsOperator> {
        let m = &self.parameter;
        let d = &self.radicand;
        let dm = derivative_rational(m, &self.variable)?;
        if dm.is_zero() {
            return Err(EllipticError::ConstantModulus);
        }
        let differentiate = |f| derivative_rational(f, &self.variable);
        let discriminant = m.mul(&scalar(1).sub(m)?)?;
        let a = scalar(1)
            .sub(&scalar(2).mul(m)?)?
            .mul(&dm)?
            .div(&discriminant)?
            .sub(&differentiate(&dm)?.div(&dm)?)?;
        let b = dm.pow(2)?.div(&scalar(-4).mul(&discriminant)?)?;
        let v = differentiate(d)?.div(&scalar(2).mul(d)?)?;
        let p = a.add(&scalar(2).mul(&v)?)?;
        let q = differentiate(&v)?
            .add(&v.pow(2)?)?
            .add(&a.mul(&v)?)?
            .add(&b)?;
        PicardFuchsOperator::new(self.variable.clone(), [q, p, scalar(1)])
    }

    /// Exact `W/π` for `W = period₁ period₂' − period₁' period₂`.
    pub fn wronskian_over_pi(&self) -> Result<RationalFunction> {
        let m = &self.parameter;
        let dm = derivative_rational(m, &self.variable)?;
        Ok(dm
            .neg()
            .div(&self.radicand.mul(m)?.mul(&scalar(1).sub(m)?)?)?)
    }
}
