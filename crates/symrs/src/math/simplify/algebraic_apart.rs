//! Exact univariate partial fractions over a supplied algebraic number field.

use symrs_algebra::MAX_PARTIAL_FRACTION_DEGREE;
use symrs_algebra::extension::{
    AlgebraicExtension, ExtPoly, ExtensionError, factor_over_extension, merge_extensions,
    rational_expr_over_extension,
};

use crate::{Expr, Symbol};

/// Decomposes a rational expression in `variable` over the compositum of `extensions`.
/// An empty slice denotes Q. Returns the polynomial quotient plus terms with
/// proper numerators over powers of monic irreducible factors. Preserves source
/// domain guards, even when cancellation removes a pole from the result.
///
/// # Errors
/// Returns an error if the expression is not rational in `variable` over the
/// supplied field, its denominator vanishes, or exact computation exceeds a
/// resource limit.
pub fn apart_over_extensions(
    expression: &Expr,
    variable: &Symbol,
    extensions: &[AlgebraicExtension],
) -> Result<Expr, ExtensionError> {
    let (field, _) = merge_extensions(extensions)?;
    let (numerator, denominator) =
        rational_expr_over_extension(&expression.without_conditions(), variable, &field)?;
    if [&numerator, &denominator]
        .into_iter()
        .filter_map(ExtPoly::degree)
        .any(|degree| degree > MAX_PARTIAL_FRACTION_DEGREE)
    {
        return Err(ExtensionError::ResourceLimit);
    }

    let (quotient, proper) = numerator.div_rem(&denominator)?;
    let mut terms = vec![quotient.to_expr(variable)];
    if !proper.is_zero() {
        for (factor, multiplicity) in factor_over_extension(&denominator)?.factors() {
            let power = factor.pow(*multiplicity)?;
            let cofactor = denominator.exact_div(&power)?;
            let inverse = invert_modulo(&cofactor, &power)?;
            let residue = proper.mul(&inverse)?.div_rem(&power)?.1;
            append_residue_terms(&mut terms, residue, factor, *multiplicity, variable)?;
        }
    }
    Ok(Expr::add(terms).with_conditions(expression.domain_conditions().iter().cloned()))
}

fn invert_modulo(value: &ExtPoly, modulus: &ExtPoly) -> Result<ExtPoly, ExtensionError> {
    let mut previous = modulus.clone();
    let mut remainder = value.div_rem(modulus)?.1;
    let mut inverse = modulus.zero_like();
    let mut next = modulus.one_like();
    while !remainder.is_zero() {
        let (quotient, reduced) = previous.div_rem(&remainder)?;
        (previous, remainder) = (remainder, reduced);
        let update = inverse.sub(&quotient.mul(&next)?)?;
        (inverse, next) = (next, update);
    }
    assert_eq!(
        previous.degree(),
        Some(0),
        "factor powers and cofactors are coprime"
    );
    inverse.scale(&previous.coefficient(0).inverse()?)
}

fn append_residue_terms(
    terms: &mut Vec<Expr>,
    mut residue: ExtPoly,
    factor: &ExtPoly,
    multiplicity: u32,
    variable: &Symbol,
) -> Result<(), ExtensionError> {
    let base = factor.to_expr(variable);
    for power in (1..=multiplicity).rev() {
        let (next, coefficient) = residue.div_rem(factor)?;
        if !coefficient.is_zero() {
            let reciprocal = Expr::pow(base.clone(), -i64::from(power))
                .map_err(|_| ExtensionError::AmbiguousEmbedding)?;
            terms.push(Expr::mul([coefficient.to_expr(variable), reciprocal]));
        }
        residue = next;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use symrs_algebra::extension::AlgebraicRoot;

    use super::*;
    use crate::DomainCondition;

    #[test]
    fn splits_rational_quadratic_over_its_radical() {
        let field = sqrt_two();
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let a = field.generator_expr();
        let den = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-2)]);
        let source = Expr::pow(den.clone(), -1).unwrap();
        let minus = subtract(&x, a);
        let plus = Expr::add([x.clone(), a.clone()]);
        let quarter = Expr::from_normalized_rational(BigRational::new(1.into(), 4.into()));
        let expected = Expr::add([
            Expr::mul([
                quarter.clone(),
                a.clone(),
                Expr::pow(minus.clone(), -1).unwrap(),
            ]),
            Expr::mul([
                Expr::integer(-1),
                quarter,
                a.clone(),
                Expr::pow(plus.clone(), -1).unwrap(),
            ]),
        ]);
        let actual =
            apart_over_extensions(&source, variable, std::slice::from_ref(&field)).unwrap();
        assert_decomposition(&source, &actual, variable, &field);
        assert_eq!(actual.without_conditions(), expected.without_conditions());
        for pole in [den, minus, plus] {
            assert!(
                actual
                    .domain_conditions()
                    .contains(&DomainCondition::NonZero(pole))
            );
        }
    }

    #[test]
    fn keeps_quotient_repeated_powers_and_proper_irreducible_numerator() {
        let root = AlgebraicRoot::new([-2, 0, 0, 1].map(rational), 0).unwrap();
        let field = AlgebraicExtension::from_root(&root);
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let a = root.to_expr();
        let linear = subtract(&x, &a);
        let linear_squared = Expr::pow(linear.clone(), 2).unwrap();
        let quadratic = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::mul([a.clone(), x.clone()]),
            Expr::pow(a.clone(), 2).unwrap(),
        ]);
        let quotient = Expr::add([x.clone(), Expr::integer(1)]);
        let linear_numerator = Expr::add([x.clone(), a.clone()]);
        let denominator = Expr::mul([linear_squared.clone(), quadratic.clone()]);
        let numerator = Expr::add([
            Expr::mul([quotient.clone(), denominator.clone()]),
            Expr::mul([a.clone(), linear.clone(), quadratic.clone()]),
            Expr::mul([Expr::integer(3), quadratic.clone()]),
            Expr::mul([linear_numerator.clone(), linear_squared]),
        ]);
        let source = Expr::mul([numerator, Expr::pow(denominator, -1).unwrap()]);
        let expected = Expr::add([
            quotient,
            Expr::mul([a, Expr::pow(linear.clone(), -1).unwrap()]),
            Expr::mul([Expr::integer(3), Expr::pow(linear, -2).unwrap()]),
            Expr::mul([linear_numerator, Expr::pow(quadratic, -1).unwrap()]),
        ]);
        let actual =
            apart_over_extensions(&source, variable, std::slice::from_ref(&field)).unwrap();
        assert_eq!(actual.without_conditions(), expected.without_conditions());
        assert_decomposition(&source, &actual, variable, &field);
    }

    #[test]
    fn cancellation_keeps_the_removed_pole_guard() {
        let field = sqrt_two();
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let a = field.generator_expr();
        let linear = subtract(&x, a);
        let source = Expr::mul([
            Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-2)]),
            Expr::pow(linear.clone(), -1).unwrap(),
        ]);
        let actual =
            apart_over_extensions(&source, variable, std::slice::from_ref(&field)).unwrap();
        assert_eq!(
            actual.without_conditions(),
            Expr::add([x.clone(), a.clone()])
        );
        assert!(
            actual
                .domain_conditions()
                .contains(&DomainCondition::NonZero(linear))
        );
        assert_decomposition(&source, &actual, variable, &field);
    }

    fn assert_decomposition(
        source: &Expr,
        actual: &Expr,
        variable: &Symbol,
        field: &AlgebraicExtension,
    ) {
        assert!(
            source
                .domain_conditions()
                .iter()
                .all(|guard| actual.domain_conditions().contains(guard))
        );
        let convert = |expression: &Expr| {
            rational_expr_over_extension(&expression.without_conditions(), variable, field).unwrap()
        };
        let (numerator, denominator) = convert(source);
        let (actual_numerator, actual_denominator) = convert(actual);
        assert_eq!(
            numerator.mul(&actual_denominator).unwrap(),
            actual_numerator.mul(&denominator).unwrap(),
        );
    }

    fn sqrt_two() -> AlgebraicExtension {
        AlgebraicExtension::new(
            [-2, 0, 1].map(rational),
            Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 2.into())).unwrap(),
        )
        .unwrap()
    }

    fn rational(value: i32) -> BigRational {
        BigRational::from_integer(value.into())
    }

    fn subtract(left: &Expr, right: &Expr) -> Expr {
        Expr::add([left.clone(), Expr::mul([Expr::integer(-1), right.clone()])])
    }
}
