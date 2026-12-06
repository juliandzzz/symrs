use std::collections::BTreeMap;

use num_traits::{Signed, ToPrimitive};
use symrs_core::{Expr, ExprView, Symbol, traversal::free_symbols};

use super::NumericVerification;

const SAMPLES: [f64; 32] = [
    -16.3, -9.1, -6.7, -4.1, -3.2, -2.7, -2.13, -1.73, -1.31, -0.91, -0.67, -0.43, -0.21, -0.09,
    -0.031, -0.003, 0.003, 0.031, 0.09, 0.21, 0.43, 0.67, 0.91, 1.31, 1.73, 2.13, 2.7, 3.2, 4.1,
    6.7, 9.1, 16.3,
];
const MIN_SAMPLES: usize = 3;
const TOLERANCE: f64 = 3.0e-6;

pub(super) fn check(integrand: &Expr, primitive: &Expr, variable: &Symbol) -> NumericVerification {
    let mut bindings: BTreeMap<_, _> = free_symbols(integrand)
        .union(&free_symbols(primitive))
        .filter(|&symbol| symbol != variable)
        .map(|symbol| (symbol.clone(), 0.0))
        .collect();
    let mut samples = 0;
    let mut max_scaled_error: f64 = 0.0;
    for seed in 0..if bindings.is_empty() { 1 } else { 4 } {
        const PARAMETERS: [f64; 8] = [0.71, 1.13, 1.79, 2.31, -0.87, -1.37, -2.17, 0.43];
        for (index, value) in bindings.values_mut().enumerate() {
            *value = PARAMETERS[(index + 2 * seed) % PARAMETERS.len()];
        }
        let environment = |symbol: &Symbol, point| {
            if symbol == variable {
                Some(point)
            } else {
                bindings.get(symbol).copied()
            }
        };
        for point in SAMPLES {
            let Some(expected) = value(integrand, &|symbol| environment(symbol, point)) else {
                continue;
            };
            let primitive_at = |x| value(primitive, &|symbol| environment(symbol, x));
            let Some(observed) = derivative_at(primitive_at, point) else {
                continue;
            };
            let scaled_error =
                (observed - expected).abs() / (1.0 + observed.abs().max(expected.abs()));
            if scaled_error > TOLERANCE {
                return NumericVerification::Mismatch {
                    point,
                    expected,
                    observed,
                };
            }
            max_scaled_error = max_scaled_error.max(scaled_error);
            samples += 1;
        }
    }
    if samples >= MIN_SAMPLES {
        NumericVerification::Passed {
            samples,
            max_scaled_error,
        }
    } else {
        NumericVerification::Inconclusive { samples }
    }
}

fn derivative_at(primitive: impl Fn(f64) -> Option<f64>, point: f64) -> Option<f64> {
    let h = 2.0_f64.powi(-17) * (1.0 + point.abs());
    let coarse = (primitive(point + h)? - primitive(point - h)?) / (2.0 * h);
    let plus = primitive(point + h / 2.0)?;
    let minus = primitive(point - h / 2.0)?;
    let fine = (plus - minus) / h;
    let correction = (fine - coarse) / 3.0;
    let result = fine + correction;
    let roundoff = (plus.abs() + minus.abs()) * f64::EPSILON / h;
    (result.is_finite() && correction.abs() + roundoff <= TOLERANCE * (1.0 + result.abs()))
        .then_some(result)
}

fn value(expression: &Expr, binding: &impl Fn(&Symbol) -> Option<f64>) -> Option<f64> {
    let result = match expression.view() {
        ExprView::Rational(r) => r.to_f64()?,
        ExprView::Symbol(symbol) => binding(symbol)?,
        ExprView::Add(terms) => terms
            .iter()
            .try_fold(0.0, |sum, term| Some(sum + value(term, binding)?))?,
        ExprView::Mul(factors) => factors.iter().try_fold(1.0, |product, factor| {
            Some(product * value(factor, binding)?)
        })?,
        ExprView::Pow { base, exponent } => value(base, binding)?.powi(exponent.to_i32()?),
        ExprView::RationalPow { base, exponent } => {
            let base = value(base, binding)?;
            if base < 0.0 && (exponent.denom() % 2_i32).is_positive() {
                let sign = if (exponent.numer() % 2_i32).abs().is_positive() {
                    -1.0
                } else {
                    1.0
                };
                sign * (-base).powf(exponent.to_f64()?)
            } else {
                base.powf(exponent.to_f64()?)
            }
        }
        ExprView::Function { function, args } => match (function.name(), args) {
            ("E", []) => std::f64::consts::E,
            ("Pi", []) => std::f64::consts::PI,
            ("ArcTan", [x, y]) => value(y, binding)?.atan2(value(x, binding)?),
            ("atan2" | "Atan2" | "ArcTan2", [y, x]) => value(y, binding)?.atan2(value(x, binding)?),
            (name, [arg]) => unary(name, value(arg, binding)?)?,
            _ => return None,
        },
    };
    result.is_finite().then_some(result)
}

fn unary(name: &str, x: f64) -> Option<f64> {
    Some(match name {
        "exp" | "Exp" => x.exp(),
        "log" | "Log" => x.ln(),
        "log_abs" => x.abs().ln(),
        "sqrt" | "Sqrt" => x.sqrt(),
        "sin" | "Sin" => x.sin(),
        "cos" | "Cos" => x.cos(),
        "tan" | "Tan" => x.tan(),
        "cot" | "Cot" => x.tan().recip(),
        "sec" | "Sec" => x.cos().recip(),
        "csc" | "Csc" => x.sin().recip(),
        "sinh" | "Sinh" => x.sinh(),
        "cosh" | "Cosh" => x.cosh(),
        "tanh" | "Tanh" => x.tanh(),
        "sech" | "Sech" => x.cosh().recip(),
        "csch" | "Csch" => x.sinh().recip(),
        "coth" | "Coth" => x.tanh().recip(),
        "ArcSin" | "asin" => x.asin(),
        "ArcCos" | "acos" => x.acos(),
        "ArcTan" | "atan" => x.atan(),
        "ArcSinh" | "asinh" => x.asinh(),
        "ArcCosh" | "acosh" => x.acosh(),
        "ArcTanh" | "atanh" => x.atanh(),
        _ => return None,
    })
}
