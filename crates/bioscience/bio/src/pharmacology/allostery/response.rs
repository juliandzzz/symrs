//! Exact inversion of saturating dose responses on nonnegative finite doses.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::Zero;
use symrs::Symbol;
use symrs::math::{RealAlgebraic, RealAlgebraicLimits, real_roots_with_limits};
use symrs_algebra::UniPolynomial;

use crate::ScalarDomain::{Frequency, Nonnegative, Positive};

use super::{AllosteryError, AllosteryLimits, BindingPolynomial, Result, require};

/// A rational dose response strictly increasing from zero towards `emax`.
/// The finite-dose domain is `[0, ∞)`; its image is `[0, emax)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DoseResponse {
    numerator: UniPolynomial,
    denominator: UniPolynomial,
    emax: BigRational,
}

/// A selected real root of `numerator − effect × denominator`.
/// The dose domain and strict monotonicity identify a unique dose.
#[derive(Clone, Debug)]
pub struct DoseInversionCertificate {
    effect: BigRational,
    dose: RealAlgebraic,
    equation: UniPolynomial,
}

impl DoseResponse {
    /// Hill response `emax × x^n/(EC50^n + x^n)` with positive integer exponent.
    ///
    /// # Errors
    /// Rejects `emax` outside `(0,1]`, nonpositive `EC50`, or a zero or excessive exponent.
    pub fn hill(
        emax: &BigRational,
        ec50: &BigRational,
        exponent: usize,
        limits: AllosteryLimits,
    ) -> Result<Self> {
        limits.check_degree(exponent)?;
        require_emax(emax)?;
        require(ec50, "EC50", Positive)?;
        let power = UniPolynomial::monomial(exponent, BigRational::from_integer(1.into()));
        let ec50_power = BigRational::new(
            ec50.numer().pow(exponent as u32),
            ec50.denom().pow(exponent as u32),
        );
        let denominator = &power + UniPolynomial::constant(ec50_power);
        Ok(Self {
            numerator: power.scale(emax),
            denominator,
            emax: emax.clone(),
        })
    }

    /// Models fractional effect as `emax × fractional occupancy`.
    ///
    /// # Errors
    /// Rejects `emax` outside `(0,1]`.
    pub fn from_binding(model: &BindingPolynomial, emax: &BigRational) -> Result<Self> {
        require_emax(emax)?;
        Ok(Self {
            numerator: model.occupancy_numerator().scale(emax),
            denominator: model.partition().clone(),
            emax: emax.clone(),
        })
    }

    /// Asymptotic fractional effect, not attained at any finite dose.
    pub fn emax(&self) -> &BigRational {
        &self.emax
    }

    /// Exact fractional effect at a rational dose.
    ///
    /// # Errors
    /// Rejects negative dose.
    pub fn evaluate(&self, dose: &BigRational) -> Result<BigRational> {
        require(dose, "dose", Nonnegative)?;
        Ok(self.numerator.evaluate(dose) / self.denominator.evaluate(dose))
    }

    /// Certifies the unique nonnegative finite dose attaining a rational effect.
    ///
    /// # Errors
    /// Rejects effects outside `[0, emax)` or propagates exact isolation budget limits.
    pub fn invert(
        &self,
        effect: &BigRational,
        limits: AllosteryLimits,
    ) -> Result<DoseInversionCertificate> {
        let equation = self.inverse_equation(effect)?;
        let dose = match equation.coefficients() {
            _ if effect.is_zero() => {
                RealAlgebraic::from_rational_with_limits(BigRational::zero(), limits.algebraic)?
            }
            [constant, linear] => {
                RealAlgebraic::from_rational_with_limits(-constant / linear, limits.algebraic)?
            }
            _ => positive_root(&equation, limits.algebraic)?,
        };
        Ok(DoseInversionCertificate {
            effect: effect.clone(),
            dose,
            equation,
        })
    }

    fn inverse_equation(&self, effect: &BigRational) -> Result<UniPolynomial> {
        require(effect, "finite-dose effect", Nonnegative)?;
        if effect >= &self.emax {
            return Err(AllosteryError::OutsideDomain("finite-dose effect"));
        }
        Ok(&self.numerator - self.denominator.scale(effect))
    }
}

impl DoseInversionCertificate {
    pub fn effect(&self) -> &BigRational {
        &self.effect
    }

    pub fn dose(&self) -> &RealAlgebraic {
        &self.dose
    }

    /// Polynomial residual before square-free reduction.
    pub fn equation(&self) -> &UniPolynomial {
        &self.equation
    }

    /// Checks the model equation, certified root, and admissibility without reinverting.
    ///
    /// # Errors
    /// Rejects a different model equation or invalid evidence; propagates algebraic limits.
    pub fn verify(&self, model: &DoseResponse, limits: AllosteryLimits) -> Result<()> {
        if self.equation != model.inverse_equation(&self.effect)? {
            return Err(AllosteryError::InvalidCertificate("dose response equation"));
        }
        self.dose.verify_certificate_with_limits(limits.algebraic)?;
        let polynomial = self.dose.defining_polynomial();
        let variable = polynomial
            .variables()
            .first()
            .ok_or(AllosteryError::InvalidCertificate("dose defining variable"))?;
        let defining =
            UniPolynomial::from_polynomial(polynomial, variable, limits.algebraic.max_degree)
                .map_err(|_| AllosteryError::InvalidCertificate("dose defining polynomial"))?;
        if self.equation.exact_quotient(&defining).is_none()
            || self
                .dose
                .compare_rational_with_limits(&BigRational::zero(), limits.algebraic)?
                == Ordering::Less
        {
            return Err(AllosteryError::InvalidCertificate(
                "admissible inverse dose",
            ));
        }
        Ok(())
    }
}

fn require_emax(emax: &BigRational) -> Result<()> {
    if emax.is_zero() {
        return Err(AllosteryError::OutsideDomain("maximal effect"));
    }
    require(emax, "maximal effect", Frequency)
}

fn positive_root(equation: &UniPolynomial, limits: RealAlgebraicLimits) -> Result<RealAlgebraic> {
    let roots = real_roots_with_limits(&equation.to_polynomial(&Symbol::new("x")), limits)?;
    let mut positive = None;
    for root in roots {
        if root.compare_rational_with_limits(&BigRational::zero(), limits)? == Ordering::Greater
            && positive.replace(root).is_some()
        {
            return Err(AllosteryError::InvalidCertificate(
                "unique positive inverse dose",
            ));
        }
    }
    positive.ok_or(AllosteryError::InvalidCertificate("positive inverse dose"))
}
