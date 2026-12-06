//! Coefficient normalization in a formal rational-function field.

#![allow(clippy::mutable_key_type)] // Expr keys are immutable apart from the structural hash cache.

use std::collections::{BTreeSet, HashMap};

use num_traits::ToPrimitive;
use symrs_algebra::{RationalFunction, RationalFunctionError};
use symrs_core::{Expr, ExprView, substitute};

pub(super) const COEFFICIENT_ERROR: &str =
    "CFT coefficients must be representable formal rational functions";

pub(super) fn normalize(expr: Expr) -> Expr {
    try_normalize(expr).expect(COEFFICIENT_ERROR)
}

pub(super) fn try_normalize(expr: Expr) -> Result<Expr, RationalFunctionError> {
    let expr = expr.without_conditions();
    match expr.view() {
        ExprView::Rational(_)
        | ExprView::Symbol(_)
        | ExprView::Function { .. }
        | ExprView::RationalPow { .. } => Ok(expr),
        _ => Ok(normalize_rational_expression(&expr)?.without_conditions()),
    }
}

fn normalize_rational_expression(expr: &Expr) -> Result<Expr, RationalFunctionError> {
    let mut atoms = BTreeSet::new();
    let mut has_opaque_atom = false;
    expr.visit_unique(|node| match node.view() {
        ExprView::Symbol(_) => {
            atoms.insert(node.clone());
        }
        ExprView::Function { .. } | ExprView::RationalPow { .. } => {
            has_opaque_atom = true;
            atoms.insert(node.clone());
        }
        _ => {}
    });
    if !has_opaque_atom {
        return RationalFunction::from_expr_algebraic(expr)?.to_expr();
    }

    // Give all atoms order-preserving fresh names, so real symbol names can never
    // collide with placeholders and the monic denominator is independent of traversal.
    let encode: HashMap<_, _> = atoms
        .into_iter()
        .enumerate()
        .map(|(index, atom)| (atom, Expr::symbol(format!("{index:020}"))))
        .collect();
    let decode = encode
        .iter()
        .map(|(atom, variable)| (variable.clone(), atom.clone()))
        .collect();
    let encoded = substitute(expr, &encode)?;
    let normalized = RationalFunction::from_expr_algebraic(&encoded)?.to_expr()?;
    decode_atom_products(&normalized, decode)
}

fn decode_atom_products(
    encoded: &Expr,
    mut atoms: HashMap<Expr, Expr>,
) -> Result<Expr, RationalFunctionError> {
    let mut powers = Vec::new();
    encoded.visit_unique(|node| {
        if let ExprView::Pow { base, exponent } = node.view()
            && let Some(atom) = atoms.get(base)
            && let Some(power) = exponent.to_u32()
        {
            // Polynomial exponents stand for repeated products. Rebuild them with
            // the same constructor as field scaling, not as opaque nested powers.
            powers.push((node.clone(), product_power(atom.clone(), power)));
        }
    });
    atoms.extend(powers);
    Ok(substitute(encoded, &atoms)?)
}

fn product_power(mut base: Expr, mut exponent: u32) -> Expr {
    let mut result = Expr::integer(1);
    while exponent > 0 {
        if exponent & 1 == 1 {
            result *= &base;
        }
        exponent >>= 1;
        if exponent != 0 {
            base = Expr::mul([base.clone(), base]);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use symrs_core::{int, sym};

    use super::super::{Field, Generator, Jet, Parity};
    use super::*;

    fn inverse(expr: Expr) -> Expr {
        Expr::pow(expr, -1).unwrap()
    }

    fn square(expr: &Expr) -> Expr {
        Expr::pow(expr.clone(), 2).unwrap()
    }

    fn neg(expr: Expr) -> Expr {
        Expr::mul([int(-1), expr])
    }

    #[test]
    fn expanded_multivariate_factors_cancel_without_pointwise_guards() {
        let x = sym("x");
        let y = sym("y");
        let numerator = Expr::add([square(&x), neg(square(&y))]);
        let denominator = Expr::add([x.clone(), neg(y.clone())]);

        let field = Field::scalar(Expr::mul([numerator, inverse(denominator)]));

        assert_eq!(field, Field::scalar(Expr::add([x, y])));
        assert!(
            field
                .terms()
                .next()
                .unwrap()
                .1
                .domain_conditions()
                .is_empty()
        );
    }

    #[test]
    fn expanded_multivariate_square_cancels_a_negative_integer_power() {
        let x = sym("x");
        let y = sym("y");
        let sum = Expr::add([x.clone(), y.clone()]);
        let square = Expr::add([square(&x), Expr::mul([int(2), x, y.clone()]), square(&y)]);
        let inverse_square = Expr::pow(sum, -2).unwrap();

        assert_eq!(
            Field::scalar(Expr::mul([square, inverse_square])),
            Field::one(),
        );
    }

    #[test]
    fn adding_rational_coefficients_combines_their_different_denominators() {
        let c = sym("c");
        let shift = Expr::add([int(22), Expr::mul([int(5), c.clone()])]);
        let left = Field::scalar(inverse(c.clone()));
        let right = Field::scalar(Expr::mul([int(5), inverse(shift.clone())]));
        let sum = Field::scalar(Expr::mul([
            Expr::add([int(22), Expr::mul([int(10), c.clone()])]),
            inverse(Expr::mul([c, shift])),
        ]));

        assert_eq!(left.plus(&right), sum);
        assert!(left.plus(&right).minus(&sum).is_zero());
    }

    #[test]
    fn opaque_function_atoms_do_not_alias_existing_symbols() {
        let x = sym("00000000000000000000");
        let f = Expr::apply("f", [x.clone()]);
        let numerator = Expr::add([square(&f), neg(square(&x))]);
        let denominator = Expr::add([f.clone(), neg(x.clone())]);

        assert_eq!(
            Field::scalar(Expr::mul([numerator, inverse(denominator)])),
            Field::scalar(Expr::add([f, x])),
        );
    }

    #[test]
    fn a_cancelled_opaque_atom_does_not_change_the_remaining_monic_denominator() {
        let a = Expr::apply("central_charge", [sym("k")]);
        let x = sym("x");
        let y = sym("y");
        let numerator = Expr::add([int(1), a.clone()]);
        let denominator = Expr::add([
            x.clone(),
            neg(y.clone()),
            Expr::mul([x.clone(), a.clone()]),
            neg(Expr::mul([y.clone(), a])),
        ]);

        assert_eq!(
            Field::scalar(Expr::mul([numerator, inverse(denominator)])),
            Field::scalar(inverse(Expr::add([x, neg(y)]))),
        );
    }

    #[test]
    fn non_integer_powers_can_be_opaque_coefficient_atoms() {
        let root = Expr::pow_rational(sym("x"), num_rational::BigRational::new(1.into(), 2.into()))
            .unwrap();
        let fraction = inverse(Expr::add([int(1), root.clone()]));

        assert_eq!(
            Field::scalar(fraction.clone()).plus(&Field::scalar(fraction).scale(root)),
            Field::one()
        );
    }

    #[test]
    fn rational_functions_of_distinct_uninterpreted_atoms_cancel_exactly() {
        let f = Expr::apply("f", [sym("x")]);
        let g = Expr::apply("f", [sym("y")]);
        let numerator = Expr::add([square(&f), neg(square(&g))]);
        let denominator = Expr::add([f.clone(), neg(g.clone())]);

        assert_eq!(
            Field::scalar(Expr::mul([numerator, inverse(denominator)])),
            Field::scalar(Expr::add([f, g])),
        );
    }

    #[test]
    fn rational_function_rendering_rebuilds_atom_products_with_expr_multiplication() {
        let root = Expr::pow_rational(sym("x"), num_rational::BigRational::new(1.into(), 2.into()))
            .unwrap();
        let denominator = inverse(Expr::add([int(1), sym("y")]));
        let numerator = Expr::add([int(1), root.clone()]);
        let square = Expr::mul([root.clone(), root.clone()]);
        let expected = Field::scalar(Expr::mul([
            Expr::add([root.clone(), square]),
            denominator.clone(),
        ]));

        assert_eq!(
            Field::scalar(Expr::mul([numerator, denominator]))
                .try_scale(root)
                .unwrap(),
            expected,
        );
    }

    #[test]
    fn checked_scalars_reject_huge_integer_powers_but_keep_opaque_arguments() {
        let power = Expr::pow(sym("x"), -(i64::from(u32::MAX) + 1)).unwrap();
        assert_eq!(
            Field::try_scalar(power.clone()),
            Err(RationalFunctionError::ExponentOverflow)
        );

        let opaque = Expr::apply("f", [power]);
        assert_eq!(
            Field::try_scalar(opaque.clone())
                .unwrap()
                .try_scale(inverse(opaque)),
            Ok(Field::one())
        );
    }

    #[test]
    fn checked_scaling_rejects_an_identically_zero_denominator() {
        let x = sym("x");
        let zero = Expr::add([
            square(&Expr::add([int(1), x.clone()])),
            neg(Expr::add([
                int(1),
                Expr::mul([int(2), x.clone()]),
                square(&x),
            ])),
        ]);

        assert_eq!(
            Field::zero().try_scale(inverse(zero)),
            Err(RationalFunctionError::ZeroDenominator)
        );
    }

    #[test]
    fn checked_merging_reports_overflow_in_intermediate_cross_products() {
        let x = sym("x");
        let n = i64::from(u32::MAX);
        let a = Field::try_scalar(Expr::pow(x.clone(), -n).unwrap()).unwrap();
        let b = Field::try_scalar(Expr::pow(x, 1 - n).unwrap()).unwrap();
        let overflow =
            RationalFunctionError::Polynomial(symrs_algebra::PolynomialError::ExponentOverflow);

        assert_eq!(a.try_plus(&b), Err(overflow.clone()));
        assert_eq!(a.try_minus(&b), Err(overflow));
    }

    #[test]
    fn field_preserves_word_order_and_removes_zero_terms() {
        let a = Jet {
            generator: Generator::new(
                "a",
                Parity::Fermionic,
                num_rational::BigRational::from_integer(1.into()),
            ),
            order: 0,
        };
        let b = Jet {
            generator: Generator::new(
                "b",
                Parity::Fermionic,
                num_rational::BigRational::from_integer(1.into()),
            ),
            order: 1,
        };
        let forward = Field::word(vec![a.clone(), b.clone()]);
        let reverse = Field::word(vec![b, a.clone()]);

        assert_ne!(forward, reverse);
        assert_eq!(a.generator.field(), Field::word(vec![a]));
        assert_eq!(forward.plus(&reverse).minus(&forward), reverse);
        assert!(forward.scale(int(0)).is_zero());
    }
}
