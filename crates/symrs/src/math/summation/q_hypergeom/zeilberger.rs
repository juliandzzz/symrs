//! q-Zeilberger elimination with certificates over Q(q,N,K).

use crate::Symbol;
use crate::math::rational_function::RationalFunction as Rat;

use super::field::{QHypergeometricError, QHypergeometricLimits, shift, validate_variables};
use super::gosper::NormalForm;

/// An exact identity for a q-hypergeometric summand with `N=q^n` and `K=q^k`.
/// Summing it gives an inhomogeneous recurrence with certificate boundary terms.
#[derive(Clone, Debug)]
pub struct QZeilbergerCertificate {
    coefficients: Vec<Rat>,
    multiplier: Rat,
    n_ratio: Rat,
    k_ratio: Rat,
    q: Symbol,
    n: Symbol,
    k: Symbol,
}

impl QZeilbergerCertificate {
    /// Coefficients of successive forward n-shifts, starting with shift zero.
    pub fn coefficients(&self) -> impl ExactSizeIterator<Item = &Rat> {
        self.coefficients.iter()
    }

    /// `G(n,k) = multiplier(N,K) F(n,k)` is the discrete flux.
    pub fn multiplier(&self) -> &Rat {
        &self.multiplier
    }

    /// Checks the telescoping identity independently of the search.
    pub fn verify(&self) -> Result<bool, QHypergeometricError> {
        let mut left = Rat::zero();
        let mut term = Rat::one();
        for (j, c) in self.coefficients.iter().enumerate() {
            if j != 0 {
                term = term.mul(&shift(
                    &self.n_ratio,
                    &self.q,
                    &self.n,
                    i32::try_from(j - 1).map_err(|_| QHypergeometricError::DimensionOverflow)?,
                )?)?;
            }
            left = left.add(&c.mul(&term)?)?;
        }
        let right = self
            .k_ratio
            .mul(&shift(&self.multiplier, &self.q, &self.k, 1)?)?
            .sub(&self.multiplier)?;
        Ok(left == right)
    }
}

/// Searches for a telescoper from the two compatible forward shift quotients.
/// Coefficients depend on `q` and `N` only; no boundary vanishing is presumed.
pub fn q_zeilberger(
    n_ratio: &Rat,
    k_ratio: &Rat,
    q: &Symbol,
    n: &Symbol,
    k: &Symbol,
    limits: QHypergeometricLimits,
) -> Result<QZeilbergerCertificate, QHypergeometricError> {
    validate_variables(n_ratio, &[q, n, k], limits)?;
    validate_variables(k_ratio, &[q, n, k], limits)?;
    if n_ratio.is_zero() || k_ratio.is_zero() {
        return Err(QHypergeometricError::ZeroShiftQuotient);
    }
    if n_ratio.mul(&shift(k_ratio, q, n, 1)?)? != k_ratio.mul(&shift(n_ratio, q, k, 1)?)? {
        return Err(QHypergeometricError::IncompatibleShiftQuotients);
    }
    let mut shifts = vec![Rat::one()];
    let mut denominator = Rat::one();
    for order in limits.orders() {
        symrs_core::check_cancelled()?;
        if order != 0 {
            let new = shifts[order - 1].mul(&shift(
                n_ratio,
                q,
                n,
                i32::try_from(order - 1).map_err(|_| QHypergeometricError::DimensionOverflow)?,
            )?)?;
            limits.check_size(&new)?;
            let factor = Rat::from_polynomial(new.denominator().clone());
            let quotient = factor.div(&denominator)?;
            denominator = denominator.mul(&Rat::from_polynomial(quotient.numerator().clone()))?;
            limits.check_size(&denominator)?;
            shifts.push(new);
        }
        // Move every shift to the common term T=F/denominator before q-Gosper elimination.
        let common_ratio = k_ratio
            .mul(&denominator)?
            .div(&shift(&denominator, q, k, 1)?)?;
        let form = NormalForm::new(&common_ratio, q, k, limits)?;
        let rhs = shifts
            .iter()
            .map(|value| denominator.mul(value))
            .collect::<Result<Vec<_>, _>>()?;
        if let Some((mut coefficients, multiplier)) = form.solve(&rhs, q, k, limits)? {
            while coefficients.last().is_some_and(Rat::is_zero) {
                coefficients.pop();
            }
            let certificate = QZeilbergerCertificate {
                coefficients,
                multiplier: multiplier.div(&denominator)?,
                n_ratio: n_ratio.clone(),
                k_ratio: k_ratio.clone(),
                q: q.clone(),
                n: n.clone(),
                k: k.clone(),
            };
            if !certificate.verify()? {
                return Err(QHypergeometricError::InvalidCertificate);
            }
            return Ok(certificate);
        }
    }
    Err(QHypergeometricError::TelescoperOrderLimit(
        *limits.orders().end(),
    ))
}
