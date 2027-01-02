//! Algebraic rational-function operations: `together`, `apart`, and `cancel`.

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs::math::partial_fraction_decomposition;
use symrs::math::simplify::field_bridge::{BridgeOptions, ExprFieldBridge, together_expr};
use symrs::math::targeted::{apart_multivariate, apart_over_extensions};
use symrs::{Expr, RationalFunction, Symbol};

use symrs_algebra::extension::AlgebraicExtension;

use crate::support::{PyErrorMapping, symrs_error};

fn rational_options() -> BridgeOptions {
    BridgeOptions {
        quadratic_radicals: true,
        gaussian_i: true,
        ..Default::default()
    }
}

pub(crate) fn together(expression: &Expr) -> PyResult<Expr> {
    together_expr(
        &symrs::simplification::combine_fractional_powers(expression, None),
        rational_options(),
    )
    .map_err(symrs_error)
}

pub(crate) fn cancel(expression: &Expr) -> PyResult<Expr> {
    together_expr(
        &symrs::simplification::combine_fractional_powers(expression, None),
        rational_options(),
    )
    .map_err(symrs_error)
}

fn rational_form(expression: &Expr) -> PyResult<RationalFunction> {
    RationalFunction::from_expr_algebraic(expression).map_err(symrs_error)
}

/// Splits an expression into `(numerator, denominator)` over a common denominator.
///
/// Negative rational powers such as `(1 + x^2)^(-3/2)` are placed in the denominator
/// with positive exponent so FOC numerator extraction works directly on radical derivatives.
pub(crate) fn as_numer_denom(expression: &Expr) -> PyResult<(Expr, Expr)> {
    let normalized = symrs::simplification::combine_fractional_powers(expression, None);
    let mut bridge = ExprFieldBridge::default();
    let rational = bridge.intern_expr(&normalized).map_err(symrs_error)?;
    let restore = |part: &symrs::Polynomial| -> PyResult<Expr> {
        let restored = bridge.restore_expr(&part.to_expr()).map_err(symrs_error)?;
        Ok(symrs::simplification::combine_fractional_powers(
            &restored, None,
        ))
    };
    Ok((
        restore(rational.numerator())?,
        restore(rational.denominator())?,
    ))
}

fn fraction_piece(numerator: &Expr, denominator: &Expr, multiplicity: u32) -> PyResult<Expr> {
    let power = Expr::pow(denominator.clone(), -BigInt::from(multiplicity)).map_err(symrs_error)?;
    Ok(Expr::mul([numerator.clone(), power]))
}

#[pyfunction]
pub(crate) fn _apart_over_extension(
    py: Python<'_>,
    expression: &crate::core::PyExpr,
    variable: &Bound<'_, PyAny>,
    extension: &Bound<'_, PyAny>,
) -> PyResult<crate::core::PyExpr> {
    let variable = crate::core::PyExpr::coerce_symbol(variable)?;
    let fields = super::extension::PyAlgebraicExtension::extract_fields(extension)?;
    py.detach(|| apart(&expression.inner, &variable, &fields))
        .map(crate::core::PyExpr::from_expr)
}

/// Decomposes a rational expression into partial fractions with respect to `variable`.
pub(crate) fn apart(
    expression: &Expr,
    variable: &Symbol,
    extensions: &[AlgebraicExtension],
) -> PyResult<Expr> {
    if !extensions.is_empty() {
        return apart_over_extensions(expression, variable, extensions)
            .map_err(PyErrorMapping::into_py_err);
    }
    let mut protector = ExprFieldBridge::default();
    protector.reserve_symbols([variable.clone()]);
    let protected = protector.protect_expr(expression).map_err(symrs_error)?;
    let univariate = protected
        .free_symbols_iter()
        .all(|symbol| symbol == variable);
    let decomposition = if univariate {
        let decomposition = partial_fraction_decomposition(&rational_form(&protected)?, variable)
            .map_err(symrs_error)?;
        let mut pieces = vec![decomposition.polynomial_part.to_expr()];
        for term in &decomposition.terms {
            pieces.push(fraction_piece(
                &term.numerator.to_expr(),
                &term.denominator.to_expr(),
                term.multiplicity,
            )?);
        }
        Expr::add(pieces)
    } else {
        apart_multivariate(&protected, std::slice::from_ref(variable)).map_err(symrs_error)?
    };
    Ok(protector
        .restore_expr(&decomposition)
        .map_err(symrs_error)?
        .with_conditions(expression.domain_conditions().iter().cloned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn together_retains_monic_guards_and_normalizes_monomial_inverses() {
        let x = Expr::symbol("x");
        let den = Expr::add([Expr::mul([Expr::integer(2), x.clone()]), Expr::integer(1)]);
        let source = Expr::pow(den, -1).unwrap();
        let half = Expr::rational(1, 2).unwrap();
        let monic = Expr::add([x.clone(), half.clone()]);
        let expected = Expr::mul([half, Expr::pow(monic, -1).unwrap()])
            .with_conditions(source.domain_conditions().iter().cloned());
        assert_eq!(together(&source).unwrap(), expected);
        let inverse = Expr::pow(x, -3).unwrap();
        let result = cancel(&inverse).unwrap();
        assert_eq!(result.without_conditions(), inverse.without_conditions());
        for guard in inverse.domain_conditions() {
            assert!(result.domain_conditions().contains(guard));
        }
    }

    #[test]
    fn rational_rewrites_retain_the_cancelled_denominator_guard() {
        let x = Expr::symbol("x");
        let hole = Expr::add([x.clone(), Expr::integer(-1)]);
        let numerator = Expr::add([Expr::pow(x, 2).unwrap(), Expr::integer(-1)]);
        let source = Expr::add([
            Expr::mul([numerator, Expr::pow(hole.clone(), -1).unwrap()]),
            Expr::integer(-2),
        ]);
        for rewrite in [together, cancel] {
            let result = rewrite(&source).unwrap();
            assert_eq!(result.without_conditions(), hole);
            assert_eq!(result.domain_conditions(), source.domain_conditions());
            assert_eq!(
                result.domain_conditions(),
                &[symrs::DomainCondition::NonZero(hole.clone())]
            );
        }
    }

    #[cfg(not(feature = "extension-module"))]
    #[test]
    fn guarded_rewrites_do_not_reintroduce_the_excluded_solution() {
        use crate::core::PyExpr;
        use crate::solvers::solve::solve_python;
        use pyo3::types::PyList;

        let x = Expr::symbol("x");
        let hole = Expr::add([x.clone(), Expr::integer(-1)]);
        let numerator = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-1)]);
        let source = Expr::add([
            Expr::mul([numerator, Expr::pow(hole, -1).unwrap()]),
            Expr::integer(-2),
        ]);
        Python::initialize();
        Python::attach(|py| {
            let variable = Py::new(py, PyExpr::from_expr(x)).unwrap();
            let roots = |equation| {
                let value = Py::new(py, PyExpr::from_expr(equation)).unwrap();
                solve_python(
                    py,
                    value.bind(py).as_any(),
                    Some(variable.bind(py).as_any()),
                    None,
                    None,
                )
                .unwrap()
                .into_bound(py)
                .cast_into::<PyList>()
                .unwrap()
            };
            assert!(roots(source.clone()).is_empty());
            for rewrite in [together, cancel] {
                let result = rewrite(&source).unwrap();
                assert!(roots(result.clone()).is_empty());
                let algebraic = roots(result.without_conditions());
                assert_eq!(algebraic.len(), 1);
                let row = algebraic
                    .get_item(0)
                    .unwrap()
                    .cast_into::<pyo3::types::PyDict>()
                    .unwrap();
                let root = row.get_item(variable.bind(py)).unwrap().unwrap();
                let root = root.extract::<PyRef<'_, PyExpr>>().unwrap();
                assert_eq!(root.inner, Expr::integer(1));
            }
        });
    }

    #[test]
    fn parametric_apart_splits_symbolic_poles_and_records_the_exceptional_locus() {
        let x = Expr::symbol("x");
        let a = Expr::symbol("a");
        let shifted = Expr::add([a.clone(), x.clone()]);
        let source = Expr::pow(Expr::mul([x.clone(), shifted]), -1).unwrap();
        let result = apart(&source, x.as_symbol().unwrap(), &[]).unwrap();
        assert!(matches!(result.view(), symrs::ExprView::Add([_, _])));
        for condition in source.domain_conditions() {
            assert!(result.domain_conditions().contains(condition));
        }
        assert!(
            result
                .domain_conditions()
                .contains(&symrs::DomainCondition::NonZero(a))
        );
        let residual = Expr::add([result, -source]);
        assert!(rational_form(&residual).unwrap().numerator().is_zero());
    }
}
