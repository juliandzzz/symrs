//! Real branches of logarithmic traces. A simple pole a+ib with residue u+iv
//! contributes u/2 log((x−a)²+b²) + v atan2(b,x−a). For b≠0 the horizontal
//! line misses the cut; for b=0 we have v=0 and only the pole is excluded.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::Qqbar;
use symrs_algebra::ball::{BallEvalLimits, ComplexBall, RealBall, evaluate_expr};

use crate::math::{RationalFunctionError, integral_transforms::root_sum};
use crate::{Expr, Symbol};

use super::lrt::{LogarithmicTrace, dummy};
use super::{IntegrationError, RationalIntegral};

impl RationalIntegral {
    /// Encloses this real primitive on `x`, including any inert algebraic `RootSum`.
    /// The precision is that of `x`. Fails if a domain restriction or the
    /// separation of a logarithm argument from zero cannot be certified.
    pub fn enclose_at(&self, x: &RealBall) -> Result<RealBall, IntegrationError> {
        let mut elementary = self.elementary_part()?;
        let mut sum = RealBall::from_integer(0, x.precision());
        for trace in &self.logarithmic_traces {
            if let Some(term) = trace.radicals(&self.variable)? {
                elementary += term;
            } else {
                sum = sum.add(&trace.enclose(x)?);
            }
        }
        let bindings = BTreeMap::from([(self.variable.clone(), x.clone())]);
        Ok(sum.add(&evaluate_expr(
            &elementary,
            x.precision(),
            &bindings,
            BallEvalLimits::unbounded(),
        )?))
    }
}

impl LogarithmicTrace {
    pub(super) fn to_expr(&self, variable: &Symbol) -> Result<Expr, RationalFunctionError> {
        if let Some(expression) = self.radicals(variable)? {
            return Ok(expression);
        }
        let t = dummy(variable);
        let pole = Expr::symbol(t.name());
        let residue = self.residues.to_polynomial(&t).to_expr();
        let delta = Expr::symbol(variable.name()) - Expr::apply("Re", [pole.clone()]);
        let b = Expr::apply("Im", [pole]);
        let norm = delta.pow_i64(2)? + b.pow_i64(2)?;
        let log = Expr::apply("log_abs", [norm]);
        let angle = Expr::apply("atan2", [b, delta]);
        let body = Expr::rational(1, 2)? * Expr::apply("Re", [residue.clone()]) * log
            + Expr::apply("Im", [residue]) * angle;
        Ok(root_sum(&self.poles, &t, body))
    }

    fn enclose(&self, x: &RealBall) -> Result<RealBall, IntegrationError> {
        let roots = Qqbar::roots(&self.poles)?;
        let residues = Qqbar::evaluate_univariate_many(&self.residues, &roots)?;
        let point = ComplexBall::from_real(x.clone());
        let mut value = RealBall::from_integer(0, x.precision());
        for (root, residue) in roots.iter().zip(residues) {
            symrs_core::check_cancelled()?;
            // Re(R(t)·Log(x−t)) is exactly the real body above, even on the
            // negative axis because R(t) is real for real t.
            let difference = point.sub(&root.enclosure(x.precision())?);
            let term = residue.enclosure(x.precision())?.mul(&difference.ln()?);
            value = value.add(term.real());
        }
        Ok(value)
    }

    fn radicals(&self, variable: &Symbol) -> Result<Option<Expr>, RationalFunctionError> {
        let x = Expr::symbol(variable.name());
        let q = &self.poles;
        match q.degree() {
            Some(2) => {
                let center = -q.coefficient(1) / num_bigint::BigInt::from(2);
                let square = &center * &center - q.coefficient(0);
                let real = square.is_positive();
                self.symmetric_pair(&x, Expr::from(center), Expr::from(square.abs()), real)
                    .map(Some)
            }
            Some(4) if q.coefficient(1).is_zero() && q.coefficient(3).is_zero() => {
                self.biquadratic(&x).map(Some)
            }
            _ => Ok(None),
        }
    }

    fn biquadratic(&self, x: &Expr) -> Result<Expr, RationalFunctionError> {
        // Solve for t² first. A nonreal t² gives two conjugate pairs with
        // opposite centers and the same strictly positive squared radius.
        let half = Expr::rational(1, 2)?;
        let mean = -self.poles.coefficient(2) / num_bigint::BigInt::from(2);
        let product = self.poles.coefficient(0);
        let discriminant = &mean * &mean - &product;
        if discriminant.is_negative() {
            let norm = sqrt(Expr::from(product))?;
            let center = sqrt(&half * (&norm + Expr::from(mean.clone())))?;
            let radius_squared = half * (norm - Expr::from(mean));
            return Ok(
                self.symmetric_pair(x, center.clone(), radius_squared.clone(), false)?
                    + self.symmetric_pair(x, -center, radius_squared, false)?,
            );
        }
        let step = sqrt(Expr::from(discriminant))?;
        let positive = [
            mean.is_positive() || product.is_negative(),
            mean.is_positive() && product.is_positive(),
        ];
        let mean = Expr::from(mean);
        let mut terms = Vec::new();
        for (square, real) in [&mean + &step, mean - step].into_iter().zip(positive) {
            let radius_squared = if real { square } else { -square };
            terms.push(self.symmetric_pair(x, Expr::integer(0), radius_squared, real)?);
        }
        Ok(Expr::add(terms))
    }

    fn symmetric_pair(
        &self,
        x: &Expr,
        center: Expr,
        radius_squared: Expr,
        real: bool,
    ) -> Result<Expr, RationalFunctionError> {
        let radius = sqrt(radius_squared.clone())?;
        if real {
            let mut terms = Vec::new();
            for pole in [&center + &radius, center - radius] {
                let residue = self
                    .residues
                    .coefficients()
                    .iter()
                    .rev()
                    .fold(Expr::integer(0), |value, c| {
                        value * &pole + Expr::from(c.clone())
                    });
                terms.push(residue * Expr::log_abs(x - pole));
            }
            return Ok(Expr::add(terms));
        }
        // Evaluate R(a+ib) as u + i·b·w, keeping b² exact. The two atan2
        // terms reduce to one affine atan, up to a single global constant.
        let (mut u, mut w) = (Expr::integer(0), Expr::integer(0));
        for c in self.residues.coefficients().iter().rev() {
            (u, w) = (
                &u * &center - &w * &radius_squared + Expr::from(c.clone()),
                u + w * &center,
            );
        }
        let delta = x - center;
        let norm = delta.pow_i64(2)? + radius_squared;
        let angle = Expr::arctan(delta.div(&radius)?.without_conditions());
        Ok(u * Expr::apply("log_abs", [norm]) - 2 * w * radius * angle)
    }
}

fn sqrt(value: Expr) -> Result<Expr, RationalFunctionError> {
    // The branch tests on the defining polynomial establish positivity.
    Ok(Expr::pow_rational(value, BigRational::new(1.into(), 2.into()))?.without_conditions())
}
