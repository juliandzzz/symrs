//! Exact scalar formulas and canonical tensor polynomials used for UFO rule recognition.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs_core::Expr;

use super::syntax::{Argument, Op, Reference, Value};
use super::{Module, Site, UfoImportError, UfoParameterKind, math_function};

pub(super) fn atom<const N: usize>(name: &str, mut arguments: [i32; N]) -> Expr {
    let mut sign = 1;
    match name {
        "Metric" | "Identity" => arguments.sort_unstable(),
        "f" => {
            for (i, &a) in arguments.iter().enumerate() {
                for &b in &arguments[i + 1..] {
                    if a == b {
                        return Expr::integer(0);
                    }
                    if a > b {
                        sign = -sign;
                    }
                }
            }
            arguments.sort_unstable();
        }
        _ => {}
    }
    Expr::mul([
        Expr::integer(sign),
        Expr::apply(name, arguments.map(Expr::integer)),
    ])
}

pub(super) fn tensor(site: Site, value: &Value<'_>) -> Result<Expr, UfoImportError> {
    match value {
        Value::Number(number) => Ok(Expr::from_normalized_rational(decimal(site, number)?)),
        Value::Unary(negative_sign, value) => {
            let expr = tensor(site, value)?;
            Ok(if *negative_sign { negative(expr) } else { expr })
        }
        Value::Binary(operation, left, right) => {
            let left = tensor(site, left)?;
            let right = tensor(site, right)?;
            match operation {
                Op::Add => Ok(Expr::add([left, right])),
                Op::Sub => Ok(subtract(left, right)),
                Op::Mul => Ok(Expr::mul([left, right])),
                Op::Div | Op::Pow => Err(site.error("division and powers are not tensor products")),
            }
        }
        Value::Call(
            Reference {
                name,
                qualifier: None,
            },
            arguments,
        ) => {
            let args = positional(site, arguments)?
                .map(|value| integer(site, "tensor index", value))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(match (*name, args.as_slice()) {
                ("Metric" | "Identity", &[a, b]) => atom(name, [a, b]),
                ("f", &[a, b, c]) => atom(name, [a, b, c]),
                ("Gamma" | "T", &[a, b, c]) => atom(name, [a, b, c]),
                ("P" | "ProjM" | "ProjP", &[a, b]) => atom(name, [a, b]),
                ("Metric" | "Identity" | "f" | "Gamma" | "T" | "P" | "ProjM" | "ProjP", _) => {
                    return Err(site.error(format!("wrong number of arguments to tensor {name}")));
                }
                _ => Expr::apply(name, args.into_iter().map(Expr::integer)),
            })
        }
        _ => Err(site.error("expected an inert tensor polynomial")),
    }
}

pub(super) fn negative(expr: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expr])
}

pub(super) fn subtract(lhs: Expr, rhs: Expr) -> Expr {
    Expr::add([lhs, negative(rhs)])
}
#[derive(Clone, Copy)]
pub(super) enum Phase {
    Real,
    Imaginary,
}

pub(super) fn component(value: Option<&Coefficient>, phase: Phase) -> Result<Expr, &'static str> {
    let value = value.ok_or("unsupported complex or unevaluated coupling coefficient")?;
    let (keep, discard) = match phase {
        Phase::Real => (&value.re, &value.im),
        Phase::Imaginary => (&value.im, &value.re),
    };
    if discard.is_zero() {
        Ok(keep.clone())
    } else {
        Err("coupling does not have the expected UFO Feynman phase")
    }
}

#[derive(Clone)]
pub(super) struct Coefficient {
    re: Expr,
    im: Expr,
}

impl Coefficient {
    fn real(re: Expr) -> Self {
        Self {
            re,
            im: Expr::integer(0),
        }
    }

    fn power(self, site: Site, exponent: i32) -> Result<Option<Self>, UfoImportError> {
        if exponent.unsigned_abs() > 256 {
            return Err(site.error("coefficient exponent exceeds 256"));
        }
        if self.im.is_zero() {
            return Ok(Some(Self::real(power(site, self.re, exponent)?)));
        }
        if self.re.is_zero() {
            let value = power(site, self.im, exponent)?;
            return Ok(Some(match exponent.rem_euclid(4) {
                0 => Self::real(value),
                1 => Self {
                    re: Expr::integer(0),
                    im: value,
                },
                2 => Self::real(negative(value)),
                _ => Self {
                    re: Expr::integer(0),
                    im: negative(value),
                },
            }));
        }
        Ok(None)
    }
}

pub(super) fn coefficient(
    site: Site,
    value: &Value<'_>,
    names: &BTreeMap<&str, UfoParameterKind>,
) -> Result<Option<Coefficient>, UfoImportError> {
    let value = match value {
        Value::Number(number) => {
            Coefficient::real(Expr::from_normalized_rational(decimal(site, number)?))
        }
        Value::Reference(Reference {
            qualifier: Some("cmath" | "math"),
            name: "pi",
        }) => Coefficient::real(Expr::symbol("Pi")),
        Value::Reference(Reference {
            qualifier: None,
            name,
        }) => match names.get(name) {
            Some(UfoParameterKind::Real) => Coefficient::real(Expr::symbol(name)),
            Some(UfoParameterKind::Complex) => return Ok(None),
            None => return Err(site.error(format!("unknown parameter in formula: {name:?}"))),
        },
        Value::Unary(negative_sign, expression) => {
            let Some(value) = coefficient(site, expression, names)? else {
                return Ok(None);
            };
            if *negative_sign {
                Coefficient {
                    re: negative(value.re),
                    im: negative(value.im),
                }
            } else {
                value
            }
        }
        Value::Binary(operation, left, right) => {
            let left = coefficient(site, left, names)?;
            let right = coefficient(site, right, names)?;
            let (Some(left), Some(right)) = (left, right) else {
                return Ok(None);
            };
            let Coefficient { re: a, im: b } = left;
            let Coefficient { re: c, im: d } = right;
            match operation {
                Op::Add => Coefficient {
                    re: Expr::add([a, c]),
                    im: Expr::add([b, d]),
                },
                Op::Sub => Coefficient {
                    re: subtract(a, c),
                    im: subtract(b, d),
                },
                Op::Mul => complex_product(a, b, c, d),
                Op::Div => {
                    let denominator = if d.is_zero() {
                        c.clone()
                    } else {
                        Expr::add([power(site, c.clone(), 2)?, power(site, d.clone(), 2)?])
                    };
                    let inverse = power(site, denominator, -1)?;
                    let Coefficient { re, im } = if d.is_zero() {
                        Coefficient { re: a, im: b }
                    } else {
                        complex_product(a, b, c, negative(d))
                    };
                    Coefficient {
                        re: Expr::mul([re, inverse.clone()]),
                        im: Expr::mul([im, inverse]),
                    }
                }
                Op::Pow => {
                    let exponent = c
                        .as_rational()
                        .filter(|n| n.is_integer())
                        .and_then(|n| n.numer().to_i32());
                    let Some(exponent) = exponent.filter(|_| d.is_zero()) else {
                        return Ok(None);
                    };
                    return Coefficient { re: a, im: b }.power(site, exponent);
                }
            }
        }
        Value::Call(function, arguments) => return formula_call(site, *function, arguments, names),
        _ => return Err(site.error("expected an inert numeric formula")),
    };
    Ok(Some(value))
}

fn formula_call(
    site: Site,
    function: Reference<'_>,
    arguments: &[Argument<'_>],
    names: &BTreeMap<&str, UfoParameterKind>,
) -> Result<Option<Coefficient>, UfoImportError> {
    let args = positional(site, arguments)?
        .map(|value| coefficient(site, value, names))
        .collect::<Result<Vec<_>, _>>()?;
    match (function.qualifier, function.name, args.as_slice()) {
        (None, "complex", [re, im]) => Ok(match (re, im) {
            (Some(re), Some(im)) if re.im.is_zero() && im.im.is_zero() => Some(Coefficient {
                re: re.re.clone(),
                im: im.re.clone(),
            }),
            _ => None,
        }),
        (None, "complexconjugate" | "re" | "im", [value]) => {
            Ok(value.as_ref().map(|arg| match function.name {
                "re" => Coefficient::real(arg.re.clone()),
                "im" => Coefficient::real(arg.im.clone()),
                _ => Coefficient {
                    re: arg.re.clone(),
                    im: negative(arg.im.clone()),
                },
            }))
        }
        (None | Some("cmath" | "math"), function, [_]) if math_function(function) => Ok(None),
        _ => Err(site.error(format!(
            "unsupported formula function or arity: {function:?}"
        ))),
    }
}

fn complex_product(a: Expr, b: Expr, c: Expr, d: Expr) -> Coefficient {
    Coefficient {
        re: subtract(
            Expr::mul([a.clone(), c.clone()]),
            Expr::mul([b.clone(), d.clone()]),
        ),
        im: Expr::add([Expr::mul([a, d]), Expr::mul([b, c])]),
    }
}

fn power(site: Site, base: Expr, exponent: i32) -> Result<Expr, UfoImportError> {
    if let Some(number) = base.as_rational() {
        let bits = number.numer().bits().max(number.denom().bits());
        if bits.saturating_mul(u64::from(exponent.unsigned_abs())) > 16_384 {
            return Err(site.error("exact numeric power exceeds UFO size limit"));
        }
    }
    Expr::pow(base, exponent).map_err(|error| site.error(error.to_string()))
}

pub(super) fn const_real(value: &Value<'_>) -> Option<BigRational> {
    let site = Site {
        module: Module::Parameters,
        line: 1,
        column: 1,
    };
    real_literal(site, value).ok()
}

pub(super) fn real_literal(site: Site, value: &Value<'_>) -> Result<BigRational, UfoImportError> {
    let number = match value {
        Value::Number(number) => decimal(site, number)?,
        Value::Unary(neg, value) => {
            let number = real_literal(site, value)?;
            if *neg { -number } else { number }
        }
        Value::Binary(operation, left, right) => {
            let a = real_literal(site, left)?;
            let b = real_literal(site, right)?;
            match operation {
                Op::Add => a + b,
                Op::Sub => a - b,
                Op::Mul => a * b,
                Op::Div if !b.is_zero() => a / b,
                _ => return Err(site.error("unsupported arithmetic in literal number")),
            }
        }
        _ => return Err(site.error("expected a literal number")),
    };
    Ok(number)
}

fn decimal(site: Site, source: &str) -> Result<BigRational, UfoImportError> {
    let (mantissa, exponent) = source.split_once(['e', 'E']).unwrap_or((source, "0"));
    let exponent = exponent
        .parse::<i32>()
        .ok()
        .filter(|n| n.unsigned_abs() <= 256)
        .ok_or_else(|| site.error("invalid decimal exponent or magnitude exceeds 256"))?;
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if whole.len() + fraction.len() > 256 {
        return Err(site.error("numeric literal exceeds 256 digits"));
    }
    let digits = format!("{whole}{fraction}")
        .parse::<BigInt>()
        .map_err(|_| site.error("invalid decimal literal"))?;
    let exp = exponent - fraction.len() as i32;
    let scale = BigInt::from(10).pow(exp.unsigned_abs());
    Ok(if exp >= 0 {
        BigRational::from_integer(digits * scale)
    } else {
        BigRational::new(digits, scale)
    })
}

pub(super) fn integer(site: Site, field: &str, value: &Value<'_>) -> Result<i32, UfoImportError> {
    let number = real_literal(site, value)?;
    if number.is_integer()
        && let Some(value) = number.numer().to_i32()
    {
        return Ok(value);
    }
    Err(site.error(format!("expected a 32-bit integer for {field:?}")))
}

fn positional<'a, 's>(
    site: Site,
    arguments: &'a [Argument<'s>],
) -> Result<impl Iterator<Item = &'a Value<'s>>, UfoImportError> {
    if arguments.iter().any(|arg| arg.key.is_some()) {
        return Err(site.error("formula arguments must be positional"));
    }
    Ok(arguments.iter().map(|arg| &arg.value))
}
