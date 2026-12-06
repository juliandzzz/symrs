//! Python-facing factorization entrypoint over Q or an algebraic extension.

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::ToPrimitive;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::{Expr, Polynomial, Symbol};
use symrs_algebra::finite_field::{
    FiniteFieldError, FiniteFieldPolynomial, MAX_FINITE_FIELD_DEGREE, PrimeField,
};

use crate::algebra::extension::factor_expression_with_extensions;
use crate::algebra::poly::factor_with_variable;
use crate::core::PyExpr;
use crate::support::symrs_error;

/// Factors a polynomial expression, optionally over an algebraic extension.
///
/// `variable` is validated against the expression; `extension` accepts the
/// same values as `factor_with_extensions`.
pub(crate) fn factor_python(
    py: Python<'_>,
    expression: &PyExpr,
    variable: Option<&Bound<'_, PyAny>>,
    extension: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    let variable = variable.map(PyExpr::coerce_symbol).transpose()?;
    if extension.is_some() {
        if let Some(selected) = &variable
            && expression
                .inner
                .free_symbols_iter()
                .any(|symbol| symbol != selected)
        {
            return Err(PyValueError::new_err(format!(
                "factor expects a polynomial in {}",
                selected.name()
            )));
        }
        let factored = factor_expression_with_extensions(py, &expression.inner, extension)?;
        return Ok(PyExpr::from_expr(factored));
    }
    Ok(PyExpr::from_expr(factor_with_variable(
        &expression.inner,
        variable.as_ref(),
    )?))
}

#[pyfunction]
#[pyo3(signature = (expression, variable, modulus))]
pub(super) fn _factor_mod_prime(
    py: Python<'_>,
    expression: &PyExpr,
    variable: Option<&Bound<'_, PyAny>>,
    modulus: u64,
) -> PyResult<PyExpr> {
    let variable = variable.map(PyExpr::coerce_symbol).transpose()?;
    let expression = &expression.inner;
    py.detach(|| factor_mod_prime(expression, variable.as_ref(), modulus))
        .map(PyExpr::from_expr)
}

fn factor_mod_prime(expression: &Expr, variable: Option<&Symbol>, modulus: u64) -> PyResult<Expr> {
    let field = PrimeField::new(modulus).map_err(symrs_error)?;
    let polynomial =
        Polynomial::from_expr(&expression.without_conditions()).map_err(symrs_error)?;
    let inferred = match polynomial.variables() {
        [] => None,
        [symbol] if variable.is_none_or(|selected| selected == symbol) => Some(symbol),
        _ => {
            return Err(PyValueError::new_err(
                "finite-field factorization requires a univariate polynomial in the selected variable",
            ));
        }
    };
    let prime = BigInt::from(modulus);
    let residue = |n: &BigInt| {
        n.mod_floor(&prime)
            .to_u64()
            .expect("residue is smaller than the u64 modulus")
    };
    let mut coefficients = Vec::new();
    for (powers, coefficient) in polynomial.terms() {
        let value = field
            .divide(residue(coefficient.numer()), residue(coefficient.denom()))
            .map_err(symrs_error)?;
        if value == 0 {
            continue;
        }
        let power = powers.first().copied().unwrap_or_default() as usize;
        if power > MAX_FINITE_FIELD_DEGREE {
            return Err(symrs_error(FiniteFieldError::PolynomialDegreeLimit {
                max_degree: MAX_FINITE_FIELD_DEGREE,
            }));
        }
        if coefficients.len() <= power {
            coefficients.resize(power + 1, 0);
        }
        coefficients[power] = value;
    }
    let image =
        FiniteFieldPolynomial::from_coefficients(field, &coefficients).map_err(symrs_error)?;
    let result = if image.is_zero() {
        Expr::integer(0)
    } else {
        let factorization = image.factor().map_err(symrs_error)?;
        let centered = |value| {
            if value > modulus / 2 {
                i128::from(value) - i128::from(modulus)
            } else {
                i128::from(value)
            }
        };
        let mut factors = vec![Expr::integer(centered(factorization.unit()))];
        for (factor, multiplicity) in factorization.factors() {
            let symbol = inferred.expect("nonconstant input has an indeterminate");
            let terms = factor
                .coefficients()
                .iter()
                .enumerate()
                .filter(|&(_, coefficient)| *coefficient != 0)
                .map(|(power, &coefficient)| {
                    let coefficient = Expr::integer(centered(coefficient));
                    if power == 0 {
                        return Ok(coefficient);
                    }
                    Ok(Expr::mul([
                        coefficient,
                        Expr::pow(Expr::symbol(symbol.name()), power).map_err(symrs_error)?,
                    ]))
                })
                .collect::<PyResult<Vec<_>>>()?;
            factors.push(Expr::pow(Expr::add(terms), *multiplicity).map_err(symrs_error)?);
        }
        Expr::mul(factors)
    };
    Ok(result.with_conditions(expression.domain_conditions().iter().cloned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modular_factorization_uses_centered_coefficients_and_checks_its_ring() {
        let x = Expr::symbol("x");
        let square = Expr::pow(x.clone(), 2).unwrap();
        let input = Expr::add([Expr::pow(x.clone(), 4).unwrap(), Expr::integer(1)]);
        let expected = Expr::mul([
            Expr::add([square.clone(), x.clone(), Expr::integer(-1)]),
            Expr::add([square, Expr::mul([Expr::integer(-1), x]), Expr::integer(-1)]),
        ]);
        assert_eq!(factor_mod_prime(&input, None, 3).unwrap(), expected);
        let hole = symrs::DomainCondition::NonZero(Expr::symbol("x"));
        let partial = input.with_domain_condition(hole.clone());
        assert_eq!(
            factor_mod_prime(&partial, None, 3).unwrap(),
            expected.with_domain_condition(hole),
        );
        let dropped = Expr::add([
            input.clone(),
            Expr::mul([Expr::integer(3), Expr::pow(Expr::symbol("x"), 257).unwrap()]),
        ]);
        assert_eq!(factor_mod_prime(&dropped, None, 3).unwrap(), expected);
        assert!(factor_mod_prime(&input, None, 4).is_err());
        assert!(factor_mod_prime(&input, Some(&Symbol::new("y")), 3).is_err());
        assert!(factor_mod_prime(&Expr::rational(1, 3).unwrap(), None, 3).is_err());
    }
}
