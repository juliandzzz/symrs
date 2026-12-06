//! Mathematica spellings shared by the reader and writer.

use std::borrow::Cow;

use num_bigint::BigInt;

use crate::math::calculus::reciprocal_inverse_alias;
/// Mathematica uses the parameter m, while the existing CAS elliptic heads use the modulus k.
#[derive(Clone, Copy)]
pub(crate) enum EllipticParameterHead {
    F,
    E,
    Pi,
}

impl EllipticParameterHead {
    const ALL: [Self; 3] = [Self::F, Self::E, Self::Pi];

    pub(crate) fn from_surface(name: &str, arity: usize) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|head| head.surface_name() == name && head.arity() == arity)
    }

    pub(crate) fn from_internal(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|head| head.internal_name() == name)
    }

    pub(crate) fn surface_name(self) -> &'static str {
        match self {
            Self::F => "EllipticF",
            Self::E => "EllipticE",
            Self::Pi => "EllipticPi",
        }
    }

    pub(crate) fn internal_name(self) -> &'static str {
        match self {
            Self::F => "symrs::math::EllipticFParameter",
            Self::E => "symrs::math::EllipticEParameter",
            Self::Pi => "symrs::math::EllipticPiParameter",
        }
    }

    pub(crate) fn arity(self) -> usize {
        match self {
            Self::F | Self::E => 2,
            Self::Pi => 3,
        }
    }
}
use crate::{AlgebraicRewrite, Expr};

use super::{Budget, ExprIoError, ExprIoResource};

pub(super) const GUARD: &str = "CAS::Guard";
pub(super) const NONZERO: &str = "CAS::NonZero";
pub(super) const PREDICATE: &str = "CAS::Predicate";
pub(super) const SYMBOL: &str = "CAS::Symbol";
pub(super) const APPLY: &str = "CAS::Apply";
pub(super) const UNRESTRICTED: &str = "CAS::Unrestricted";
pub(super) const REAL_RATIONAL_POWER: &str = "CAS::RealRationalPower";

pub(super) fn parse_head(name: &str, arity: usize) -> &str {
    if let Some(head) = reciprocal_inverse_alias(name, arity) {
        return head;
    }
    if let Some(head) = EllipticParameterHead::from_surface(name, arity) {
        return head.internal_name();
    }
    HEAD_NAMES
        .iter()
        .find_map(|&(external, internal)| (external == name).then_some(internal))
        .unwrap_or(name)
}

pub(super) fn print_head(name: &str, arity: usize) -> Option<Cow<'_, str>> {
    if let Some(head) = EllipticParameterHead::from_internal(name)
        && head.arity() == arity
    {
        return Some(Cow::Borrowed(head.surface_name()));
    }
    if let Some(external) = HEAD_NAMES
        .iter()
        .find_map(|&(external, internal)| (internal == name).then_some(external))
    {
        Some(Cow::Borrowed(external))
    } else if parse_head(name, arity) == name
        && !matches!(
            name,
            GUARD | SYMBOL | APPLY | UNRESTRICTED | REAL_RATIONAL_POWER
        )
        && !(name == "Power" && arity == 2)
    {
        print_name(name)
    } else {
        None
    }
}

pub(super) fn print_name(name: &str) -> Option<Cow<'_, str>> {
    if !name.split("::").all(|part| {
        let mut chars = part.chars();
        chars
            .next()
            .is_some_and(|ch| ch == '$' || ch.is_alphabetic())
            && chars.all(|ch| ch == '$' || ch.is_alphanumeric())
    }) {
        return None;
    }
    Some(if name.contains("::") {
        Cow::Owned(name.replace("::", "`"))
    } else {
        Cow::Borrowed(name)
    })
}

pub(super) fn parse_number(
    input: &str,
    offset: usize,
    budget: &Budget,
) -> Result<(Expr, usize), ExprIoError> {
    let whole = digit_count(input);
    let mut end = whole;
    let fraction = if input.as_bytes().get(end) == Some(&b'.') {
        end += 1;
        let digits = digit_count(&input[end..]);
        let fraction = &input[end..end + digits];
        end += digits;
        fraction
    } else {
        ""
    };
    let digits = whole + fraction.len();
    if digits == 0 {
        return Err(ExprIoError::InvalidSyntax { offset });
    }
    budget.check_integer_digits(digits)?;
    let (exponent, end) = parse_exponent(input, offset, end, budget)?;
    let scale = exponent.checked_sub(fraction.len() as i64);
    let limit = budget.limits.max_integer_digits;
    let Some(scale) = scale.filter(|scale| scale.unsigned_abs() <= limit as u64) else {
        return Err(integer_digit_limit(limit));
    };
    let magnitude = u32::try_from(scale.unsigned_abs()).map_err(|_| integer_digit_limit(limit))?;
    let coefficient = if fraction.is_empty() {
        BigInt::parse_bytes(&input.as_bytes()[..whole], 10)
    } else {
        let significand = [&input[..whole], fraction].concat();
        BigInt::parse_bytes(significand.as_bytes(), 10)
    }
    .expect("nonempty ASCII digits were scanned");
    let factor = BigInt::from(10_u8).pow(magnitude);
    let result = if scale < 0 {
        Expr::rational(coefficient, factor)?
    } else {
        Expr::integer(coefficient * factor)
    };
    Ok((result, end))
}

pub(super) fn parse_escape(input: &str, offset: usize) -> Result<(char, usize), ExprIoError> {
    input
        .get(..4)
        .filter(|digits| digits.bytes().all(|ch| ch.is_ascii_hexdigit()))
        .and_then(|digits| u32::from_str_radix(digits, 16).ok())
        .and_then(char::from_u32)
        .map(|ch| (ch, 4))
        .ok_or(ExprIoError::InvalidSyntax { offset })
}

pub(super) fn unrestricted(expression: &Expr) -> Result<Expr, ExprIoError> {
    // A zero-pass algebraic simplification applies only the core's domain erasure.
    Ok(AlgebraicRewrite.simplify(expression, &[], 0)?.expression)
}

fn parse_exponent(
    input: &str,
    offset: usize,
    end: usize,
    budget: &Budget,
) -> Result<(i64, usize), ExprIoError> {
    let suffix = &input.as_bytes()[end..];
    let start = match suffix {
        [b'*', b'^', ..] => end + 2,
        [b'e' | b'E', b'0'..=b'9', ..] | [b'e' | b'E', b'+' | b'-', b'0'..=b'9', ..] => end + 1,
        _ => return Ok((0, end)),
    };
    let digit_start = start + usize::from(matches!(input.as_bytes().get(start), Some(b'+' | b'-')));
    let digits = digit_count(&input[digit_start..]);
    if digits == 0 {
        return Err(ExprIoError::InvalidSyntax {
            offset: offset + digit_start,
        });
    }
    budget.check_integer_digits(digits)?;
    let end = digit_start + digits;
    let exponent = input[start..end]
        .parse()
        .map_err(|_| integer_digit_limit(budget.limits.max_integer_digits))?;
    Ok((exponent, end))
}

fn digit_count(input: &str) -> usize {
    input.bytes().take_while(u8::is_ascii_digit).count()
}

fn integer_digit_limit(limit: usize) -> ExprIoError {
    ExprIoError::ResourceLimit {
        resource: ExprIoResource::IntegerDigits,
        limit,
    }
}

const HEAD_NAMES: &[(&str, &str)] = &[
    ("Cos", "cos"),
    ("Sin", "sin"),
    ("Tan", "tan"),
    ("Cot", "cot"),
    ("Sec", "sec"),
    ("Csc", "csc"),
    ("Exp", "exp"),
    ("Log", "log"),
    ("Sqrt", "sqrt"),
    ("Sinh", "sinh"),
    ("Cosh", "cosh"),
    ("Tanh", "tanh"),
    ("Coth", "coth"),
    ("Sech", "sech"),
    ("Csch", "csch"),
];
