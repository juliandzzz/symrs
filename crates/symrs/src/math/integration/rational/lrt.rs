//! Lazard–Rioboo–Trager in the finite étale algebra Q[X]/D.
//! For square-free D, R = A/D′ mod D maps each pole to its residue. The monic
//! residue resultant is Res_X(D, t−R); a factor U of multiplicity m picks out
//! gcd(D,U(R)), the union of the degree-m logarithmic arguments over U.

use num_traits::One;
use symrs_algebra::{FactorizationOutcome, factor_univariate_polynomial, resultant};

use crate::{RationalFunction, Symbol, UniPolynomial};

use super::hermite::SimpleFraction;
use super::{
    IntegrationError, LogAbsTerm, RationalIntegral, RationalIntegrationLimits,
    dense_from_polynomial,
};

/// The sum over D(a)=0 of R(a)·log(x−a), rendered only in real coordinates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct LogarithmicTrace {
    pub(super) poles: UniPolynomial,
    pub(super) residues: UniPolynomial,
}

impl LogarithmicTrace {
    pub(super) fn derivative(
        &self,
        variable: &Symbol,
    ) -> Result<RationalFunction, IntegrationError> {
        if self.poles.degree() <= Some(1)
            || self.residues.degree() >= self.poles.degree()
            || !self.poles.leading_coefficient().is_some_and(One::is_one)
        {
            return Err(IntegrationError::CertificateMismatch);
        }
        // Both proper fractions have residue R(a) at every simple pole a.
        // Uniqueness determines the numerator without the original integrand.
        let numerator = self
            .poles
            .derivative()
            .try_mul(&self.residues)?
            .try_residue(&self.poles)?
            .ok_or(IntegrationError::CertificateMismatch)?;
        let derivative = numerator.to_rational_function(&self.poles, variable)?;
        // A repeated pole or zero residue would cancel a factor. Requiring the
        // full monic denominator proves both square-freeness and pole coverage.
        if derivative.denominator() != &self.poles.to_polynomial(variable) {
            return Err(IntegrationError::CertificateMismatch);
        }
        Ok(derivative)
    }
}

pub(super) fn integrate(
    integral: &mut RationalIntegral,
    fraction: SimpleFraction,
    limits: RationalIntegrationLimits,
) -> Result<(), IntegrationError> {
    let SimpleFraction {
        numerator,
        denominator,
    } = fraction;
    let inverse = denominator
        .derivative()
        .inverse_mod(&denominator)?
        .ok_or(IntegrationError::PartialFractionFailure)?;
    limits.check_bits(inverse.coefficient_bits())?;
    let residues = numerator
        .try_mul(&inverse)?
        .try_residue(&denominator)?
        .ok_or(IntegrationError::PolynomialDivisionByZero)?;
    limits.check_bits(residues.coefficient_bits())?;
    if residues.degree() <= Some(0) {
        append(integral, denominator, residues);
        return Ok(());
    }
    if residues.degree() == Some(1) {
        // Res(D,t−a−bX) = b^deg(D)·D((t−a)/b): factor in X to avoid
        // introducing exponentially scaled coefficients, e.g. for X^n+1.
        return split_orbits(integral, denominator, &residues, limits);
    }
    let variable = &integral.variable;
    let t = dummy(variable);
    let indeterminate = UniPolynomial::monomial(1, One::one()).to_polynomial(&t);
    let equation = indeterminate.add(&-residues.to_polynomial(variable));
    let resultant = resultant(&denominator.to_polynomial(variable), &equation, variable)?;
    let resultant = dense_from_polynomial(&resultant, &t, limits)?;
    let factors = factors(&resultant, &t, limits)?;
    let mut remaining = denominator;
    for (index, (factor, multiplicity)) in factors.iter().enumerate() {
        symrs_core::check_cancelled()?;
        let poles = if index + 1 == factors.len() {
            std::mem::replace(&mut remaining, UniPolynomial::one())
        } else {
            let poles = fibre(&remaining, &residues, factor, limits)?;
            let (quotient, remainder) = remaining
                .try_div_rem(&poles)?
                .ok_or(IntegrationError::PolynomialDivisionByZero)?;
            if !remainder.is_zero() {
                return Err(IntegrationError::PolynomialDivisionFailure);
            }
            remaining = quotient;
            poles
        };
        if poles.degree()
            != factor
                .degree()
                .and_then(|d| d.checked_mul(*multiplicity as usize))
        {
            return Err(IntegrationError::CertificateMismatch);
        }
        let residue = residues
            .clone()
            .try_residue(&poles)?
            .ok_or(IntegrationError::PolynomialDivisionByZero)?;
        limits.check_bits(residue.coefficient_bits())?;
        // At multiplicity one each pole is determined by its residue. Only
        // larger nonrational fibres need splitting for real presentation.
        if *multiplicity == 1 || residue.degree() <= Some(0) {
            append(integral, poles, residue);
        } else {
            split_orbits(integral, poles, &residue, limits)?;
        }
    }
    Ok(())
}

fn fibre(
    poles: &UniPolynomial,
    residues: &UniPolynomial,
    factor: &UniPolynomial,
    limits: RationalIntegrationLimits,
) -> Result<UniPolynomial, IntegrationError> {
    // Specialize the residue factor in the pole algebra before taking the gcd.
    let mut value = UniPolynomial::zero();
    for coefficient in factor.coefficients().iter().rev() {
        value = (value.try_mul(residues)? + UniPolynomial::constant(coefficient.clone()))
            .try_residue(poles)?
            .ok_or(IntegrationError::PolynomialDivisionByZero)?;
        limits.check_bits(value.coefficient_bits())?;
    }
    Ok(value.extended_gcd_witness(poles)?.0)
}

fn append(integral: &mut RationalIntegral, poles: UniPolynomial, residues: UniPolynomial) {
    if residues.is_zero() {
        return;
    }
    if residues.degree() == Some(0) {
        let argument = poles.to_polynomial(&integral.variable);
        if !integral.domain_requirements.contains(&argument) {
            integral.domain_requirements.push(argument.clone());
        }
        integral.logarithmic_terms.push(LogAbsTerm {
            coefficient: residues.coefficient(0),
            argument,
            positive_argument: false,
        });
    } else {
        integral
            .logarithmic_traces
            .push(LogarithmicTrace { poles, residues });
    }
}

fn split_orbits(
    integral: &mut RationalIntegral,
    poles: UniPolynomial,
    residues: &UniPolynomial,
    limits: RationalIntegrationLimits,
) -> Result<(), IntegrationError> {
    for (poles, _) in factors(&poles, &integral.variable, limits)? {
        let residues = residues
            .clone()
            .try_residue(&poles)?
            .ok_or(IntegrationError::PolynomialDivisionByZero)?;
        limits.check_bits(residues.coefficient_bits())?;
        append(integral, poles, residues);
    }
    Ok(())
}

fn factors(
    polynomial: &UniPolynomial,
    variable: &Symbol,
    limits: RationalIntegrationLimits,
) -> Result<Vec<(UniPolynomial, u32)>, IntegrationError> {
    let factorization = factor_univariate_polynomial(&polynomial.to_polynomial(variable))?;
    let FactorizationOutcome::Complete(factorization) = factorization else {
        return Err(IntegrationError::UnsupportedDenominator);
    };
    factorization
        .factors()
        .iter()
        .map(|factor| {
            let polynomial = dense_from_polynomial(factor.polynomial(), variable, limits)?;
            Ok((polynomial, factor.multiplicity()))
        })
        .collect()
}

pub(super) fn dummy(variable: &Symbol) -> Symbol {
    Symbol::new(if variable.name() == "__pole" {
        "__pole1"
    } else {
        "__pole"
    })
}
