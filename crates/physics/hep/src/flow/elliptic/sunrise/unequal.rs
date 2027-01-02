use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::RationalFunction;
use symrs_core::Symbol;

use super::super::integer;
use super::{
    EllipticError, PicardFuchsOperator, QuarticPeriods, Result, derivative_rational, scalar,
};

/// D=2 sunrise in the dimensionful invariant s=p², with three positive rational
/// masses (not mass squares). The graph cubic and cut quartic need not have the same j.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnequalMassSunrise {
    variable: Symbol,
    masses: [BigRational; 3],
    a: RationalFunction,
    b: RationalFunction,
}

impl UnequalMassSunrise {
    pub fn new(variable: Symbol, masses: [BigRational; 3]) -> Result<Self> {
        if masses.iter().any(|m| !m.is_positive()) {
            return Err(EllipticError::NonpositiveMass);
        }
        let [x, y, z] = masses.each_ref().map(|m| m * m);
        let s = RationalFunction::variable(variable.clone());
        let a = s
            .sub(&RationalFunction::from_rational(&x + &y + &z))?
            .pow(2)?
            .sub(&RationalFunction::from_rational(
                integer(4) * (&x * &y + &y * &z + &z * &x),
            ))?;
        let b = s.mul(&RationalFunction::from_rational(integer(16) * x * y * z))?;
        Ok(Self {
            variable,
            masses,
            a,
            b,
        })
    }

    pub fn variable(&self) -> &Symbol {
        &self.variable
    }

    pub fn masses(&self) -> &[BigRational; 3] {
        &self.masses
    }

    /// On the graph cubic v² = u³ + A u² + B u, reduce derivatives of
    /// (du/v, u du/v) modulo exact differentials d((αu+βu²)/v). The resulting
    /// connection is [[c,d],[-B d,-c]]. Eliminating the second period gives
    /// the monic scalar operator in s, without introducing √s.
    pub fn operator(&self) -> Result<PicardFuchsOperator> {
        let derivative = |f| derivative_rational(f, &self.variable);
        let da = derivative(&self.a)?;
        let db = derivative(&self.b)?;
        let denominator = scalar(2).mul(&self.a.pow(2)?.sub(&scalar(4).mul(&self.b)?)?)?;
        let c = scalar(2)
            .mul(&db)?
            .sub(&self.a.mul(&da)?)?
            .div(&denominator)?;
        let d = self
            .a
            .mul(&db)?
            .div(&self.b)?
            .sub(&scalar(2).mul(&da)?)?
            .div(&denominator)?;
        let p = derivative(&d)?.neg().div(&d)?;
        let q = self
            .b
            .mul(&d.pow(2)?)?
            .sub(&derivative(&c)?)?
            .sub(&c.pow(2)?)?
            .sub(&p.mul(&c)?)?;
        PicardFuchsOperator::new(self.variable.clone(), [q, p, scalar(1)])
    }

    /// Two-body phase-space cut in r = √s, ordered for r > m₁+m₂+m₃.
    pub fn periods_d2(&self, variable: Symbol) -> Result<QuarticPeriods> {
        let [x, y, z] = &self.masses;
        let r = RationalFunction::variable(variable.clone());
        let m = RationalFunction::from_rational(z.clone());
        QuarticPeriods::new(
            variable,
            [
                RationalFunction::from_rational((x - y).pow(2)),
                RationalFunction::from_rational((x + y).pow(2)),
                r.sub(&m)?.pow(2)?,
                r.add(&m)?.pow(2)?,
            ],
        )
    }

    /// Smooth graph fiber in (a₁,a₂,a₃,a₄,a₆) order, ready for EllipticCurveQ.
    pub fn weierstrass_coefficients(&self, point: BigRational) -> Result<[BigRational; 5]> {
        let values = HashMap::from([(self.variable.clone(), point)]);
        let a = self.a.evaluate(&values)?;
        let b = self.b.evaluate(&values)?;
        if b.is_zero() || &a * &a == integer(4) * &b {
            return Err(EllipticError::SingularFiber);
        }
        Ok([integer(0), a, integer(0), b, integer(0)])
    }

    /// j of the Symanzik graph cubic, not the phase-space cut quartic.
    pub fn j_invariant(&self, point: BigRational) -> Result<BigRational> {
        let [_, a, _, b, _] = self.weierstrass_coefficients(point)?;
        let a2 = a.pow(2);
        Ok(integer(256) * (&a2 - integer(3) * &b).pow(3) / (b.pow(2) * (a2 - integer(4) * b)))
    }
}
