use std::cmp::Ordering;
use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::{
    Expr, ExprView, Polynomial, RealAlgebraic, RealAlgebraicLimits, Symbol, real_roots_with_limits,
};

use crate::CrntError;

const DEFAULT_POINT_VALUE_NODES: usize = 4_096;

pub(super) fn exact_sample(
    symbols: impl IntoIterator<Item = Symbol>,
    point: &BTreeMap<Symbol, Expr>,
) -> Result<Vec<(Symbol, RealAlgebraic)>, CrntError> {
    symbols
        .into_iter()
        .map(|symbol| {
            let value = point
                .get(&symbol)
                .ok_or_else(|| CrntError::MissingValue(symbol.clone()))?;
            Ok((symbol.clone(), exact_coordinate(value, &symbol)?))
        })
        .collect()
}

fn exact_coordinate(value: &Expr, symbol: &Symbol) -> Result<RealAlgebraic, CrntError> {
    if value.node_count() > DEFAULT_POINT_VALUE_NODES {
        return Err(CrntError::PointExpressionLimit {
            symbol: symbol.clone(),
            limit: DEFAULT_POINT_VALUE_NODES,
        });
    }
    if value.free_symbols_iter().next().is_some() || !value.domain_conditions().is_empty() {
        return Err(CrntError::UnsupportedPointValue(symbol.clone()));
    }
    let simplified = symrs::simplify_full(value, None);
    let zero = RealAlgebraic::from_rational(BigRational::zero())?;
    let coordinate = if let Some(rational) = simplified.as_rational() {
        RealAlgebraic::from_rational(rational.clone())?
    } else {
        let Some((coefficient, radicand)) = radical_form(&simplified) else {
            return Err(CrntError::UnsupportedPointValue(symbol.clone()));
        };
        if !coefficient.is_positive() || !radicand.is_positive() {
            return Err(CrntError::NonPositiveValue(symbol.clone()));
        }
        let polynomial = radical_polynomial(&radicand)?;
        let positive = real_roots_with_limits(&polynomial, RealAlgebraicLimits::default())?
            .into_iter()
            .find(|root| {
                root.compare(&zero)
                    .is_ok_and(|ordering| ordering == Ordering::Greater)
            })
            .ok_or_else(|| CrntError::UnsupportedPointValue(symbol.clone()))?;
        positive.scale_rational(&coefficient)?
    };
    if coordinate.compare(&zero)? != Ordering::Greater {
        return Err(CrntError::NonPositiveValue(symbol.clone()));
    }
    Ok(coordinate)
}

fn radical_polynomial(radicand: &BigRational) -> Result<Polynomial, CrntError> {
    let variable = Expr::symbol("_crnt_radical");
    let expression = Expr::add([
        Expr::pow(variable, 2)?,
        Expr::mul([
            Expr::integer(-1),
            Expr::from_normalized_rational(radicand.clone()),
        ]),
    ]);
    Ok(Polynomial::from_expr(&expression)?)
}

fn radical_form(value: &Expr) -> Option<(BigRational, BigRational)> {
    match value.view() {
        ExprView::RationalPow { base, exponent }
            if exponent == &BigRational::new(1.into(), 2.into()) =>
        {
            Some((BigRational::one(), base.as_rational()?.clone()))
        }
        ExprView::Function { function, args } if function.name().eq_ignore_ascii_case("sqrt") => {
            let [argument] = args else {
                return None;
            };
            Some((BigRational::one(), argument.as_rational()?.clone()))
        }
        ExprView::Mul(factors) => {
            let mut coefficient = BigRational::one();
            let mut radicand = None;
            for factor in factors {
                if let Some(rational) = factor.as_rational() {
                    coefficient *= rational;
                    continue;
                }
                let (factor_coefficient, factor_radicand) = radical_form(factor)?;
                if radicand.is_some() {
                    return None;
                }
                coefficient *= factor_coefficient;
                radicand = Some(factor_radicand);
            }
            Some((coefficient, radicand?))
        }
        _ => None,
    }
}
