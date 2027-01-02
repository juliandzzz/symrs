//! Quotient arithmetic over Q(parameters) for lifted number fields.

use super::ExtPoly;
use crate::parametric::sparse::split_variable;
use crate::polynomial::canonical_support;
use crate::{
    AlgebraicLift, ExtensionError, ParametricPolynomial, ParametricPolynomialError, Polynomial,
    PolynomialError, RationalFunction, RationalFunctionError, Symbol, UniPolynomial,
};
use symrs_core::check_cancelled;

impl AlgebraicLift {
    /// Reduce in the power basis without allocating up to a sparse input exponent.
    pub fn reduce_polynomial(&self, poly: &Polynomial) -> Result<Polynomial, ExtensionError> {
        check_cancelled()?;
        let Ok(axis) = poly.variables().binary_search(self.generator_symbol()) else {
            return Ok(poly.clone());
        };
        if poly
            .terms()
            .all(|(m, _)| (m[axis] as usize) < self.extension().degree())
        {
            return Ok(poly.clone());
        }
        let generator = self.extension().generator();
        let mut result = Polynomial::zero();
        for (degree, coefficient) in split_variable::<u32>(poly, self.generator_symbol())? {
            let power = generator
                .pow(degree.into())?
                .power_basis()
                .to_polynomial(self.generator_symbol());
            result = result.add(&coefficient.mul(&power).map_err(polynomial_error)?);
        }
        Ok(canonical_support(result))
    }

    /// Interpret a lifted polynomial as an element of `K[x]` in the selected
    /// embedding. Return `None` for additional parameters or if `x` names the
    /// field generator itself. Coordinates need not already be reduced.
    pub fn univariate_in(
        &self,
        polynomial: &Polynomial,
        x: &Symbol,
    ) -> Result<Option<ExtPoly>, ExtensionError> {
        check_cancelled()?;
        if x == self.generator_symbol() {
            return Ok(None);
        }
        let reduced = self.reduce_polynomial(polynomial)?;
        if reduced
            .variables()
            .iter()
            .any(|v| v != x && v != self.generator_symbol())
        {
            return Ok(None);
        }
        let field = self.extension();
        let polynomial =
            ParametricPolynomial::from_polynomial(&reduced, x).map_err(parametric_error)?;
        let mut values = Vec::with_capacity(polynomial.coefficients().len());
        for coefficient in polynomial.into_coefficients() {
            check_cancelled()?;
            let coordinates = UniPolynomial::from_polynomial(
                coefficient.numerator(),
                self.generator_symbol(),
                field.degree(),
            )
            .map_err(|_| ExtensionError::ResourceLimit)?;
            values.push(field.from_coefficients(coordinates.into_coefficients()));
        }
        ExtPoly::new(field, values).map(Some)
    }

    /// Cancel outer variables in K(x,p) only when required. For denominators
    /// in K[p] a norm would introduce poles at conjugate parameter values.
    pub(crate) fn reduce_parametric(
        &self,
        value: &RationalFunction,
        parameters: &[Symbol],
    ) -> Result<RationalFunction, ExtensionError> {
        if value
            .denominator()
            .variables()
            .iter()
            .all(|v| v == self.generator_symbol() || parameters.contains(v))
        {
            self.reduce_preserving_poles(value)
        } else {
            self.reduce_rational(value)
        }
    }

    /// Reduce both parts in the selected embedding, inverting only scalar
    /// denominators. A parameter-dependent norm would add spurious poles at
    /// conjugate roots. Callers must still retain the original domain guards.
    pub fn reduce_preserving_poles(
        &self,
        rf: &RationalFunction,
    ) -> Result<RationalFunction, ExtensionError> {
        let denominator = self.reduce_polynomial(rf.denominator())?;
        if !self.contains_parameters(&denominator) {
            return self.reduce_rational(rf);
        }
        RationalFunction::new(self.reduce_polynomial(rf.numerator())?, denominator)
            .map_err(rational_error)
    }

    /// Return a reduced numerator over a generator-free denominator. A denominator
    /// vanishing in the number field is an error, even if the numerator also vanishes.
    pub fn reduce_rational(
        &self,
        rf: &RationalFunction,
    ) -> Result<RationalFunction, ExtensionError> {
        check_cancelled()?;
        if !rf.numerator().variables().contains(self.generator_symbol())
            && !rf
                .denominator()
                .variables()
                .contains(self.generator_symbol())
        {
            return Ok(rf.clone());
        }
        let numerator = self.reduce_polynomial(rf.numerator())?;
        let denominator = self.reduce_polynomial(rf.denominator())?;
        if denominator.is_zero() {
            return Err(ExtensionError::DivisionByZero);
        }
        if !denominator.variables().contains(self.generator_symbol()) {
            return RationalFunction::new(numerator, denominator).map_err(rational_error);
        }
        // Bézout in Q(parameters)[alpha] keeps parameter poles out of the field generator.
        let parameterize = |p: &Polynomial| {
            ParametricPolynomial::from_polynomial(p, self.generator_symbol())
                .map_err(parametric_error)
        };
        let modulus = parameterize(
            &self
                .minimal_polynomial()
                .to_polynomial(self.generator_symbol()),
        )?;
        let inverse = parameterize(&denominator)?
            .inverse_mod(&modulus)
            .map_err(parametric_error)?
            .ok_or(ExtensionError::DivisionByZero)?;
        let (_, residue) = parameterize(&numerator)?
            .mul(&inverse)
            .and_then(|p| p.div_rem(&modulus))
            .map_err(parametric_error)?;
        let alpha = RationalFunction::variable(self.generator_symbol().clone());
        residue
            .coefficients()
            .iter()
            .rev()
            .try_fold(RationalFunction::zero(), |acc, c| {
                acc.mul(&alpha)
                    .and_then(|value| value.add(c))
                    .map_err(rational_error)
            })
    }
}

fn polynomial_error(error: PolynomialError) -> ExtensionError {
    match error {
        PolynomialError::Cancelled(e) => e.into(),
        PolynomialError::ResourceLimit(_) | PolynomialError::ExponentOverflow => {
            ExtensionError::ResourceLimit
        }
        _ => ExtensionError::CertificationFailed,
    }
}

fn rational_error(error: RationalFunctionError) -> ExtensionError {
    match error {
        RationalFunctionError::Polynomial(error) => polynomial_error(error),
        RationalFunctionError::ZeroDenominator => ExtensionError::DivisionByZero,
        _ => ExtensionError::CertificationFailed,
    }
}

fn parametric_error(error: ParametricPolynomialError) -> ExtensionError {
    match error {
        ParametricPolynomialError::Cancelled(e) => e.into(),
        ParametricPolynomialError::DenseAllocation => ExtensionError::ResourceLimit,
        ParametricPolynomialError::Coefficient(error) => rational_error(error),
        _ => ExtensionError::CertificationFailed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;

    #[test]
    fn lifted_univariate_reduces_coordinates_and_keeps_selected_poles() {
        let root = Expr::apply("sqrt", [Expr::integer(2)]);
        let x = Symbol::new("x");
        let lift = AlgebraicLift::from_exprs_default([&root]).unwrap().unwrap();
        let alpha = Expr::from(lift.generator_symbol());
        let t = Expr::from(&x);
        let p = Polynomial::from_expr(
            &(Expr::pow(t.clone(), 2).unwrap() - Expr::pow(alpha.clone(), 3).unwrap()),
        )
        .unwrap();
        let poly = lift.univariate_in(&p, &x).unwrap().unwrap();
        assert_eq!(poly.degree(), Some(2));
        assert!(poly.coefficient(1).is_zero());
        assert_eq!(
            poly.coefficient(0),
            lift.extension().generator().pow(3).unwrap().neg()
        );
        assert!(lift.univariate_in(&p, &Symbol::new("y")).unwrap().is_none());
        let denominator = t + alpha;
        let fraction =
            RationalFunction::from_expr_algebraic(&Expr::pow(denominator, -1).unwrap()).unwrap();
        assert_eq!(lift.reduce_preserving_poles(&fraction).unwrap(), fraction);
    }
}
