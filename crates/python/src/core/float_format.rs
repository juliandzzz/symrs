//! PEP 3101 numeric format specifier support for exact rational-backed `Float` values.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::PyResult;

const MAX_FORMAT_PRECISION: usize = 10_000;
const MAX_FORMAT_WIDTH: usize = 10_000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Align {
    Left,
    Right,
    SignAware,
    Center,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Sign {
    Minus,
    Plus,
    Space,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FormatType {
    Default,
    FixedLower,
    FixedUpper,
    ExpLower,
    ExpUpper,
    GeneralLower,
    GeneralUpper,
    Percent,
}

#[derive(Clone, Copy, Debug)]
struct FormatSpec {
    fill: char,
    align: Option<Align>,
    sign: Sign,
    coerce_neg_zero: bool,
    alternate: bool,
    zero_pad: bool,
    width: usize,
    grouping: Option<char>,
    precision: Option<usize>,
    kind: FormatType,
}

pub(crate) fn format_rational(
    value: &BigRational,
    format_spec: &str,
    default_display: &str,
) -> PyResult<String> {
    if format_spec.is_empty() {
        return Ok(default_display.to_owned());
    }
    let spec = parse_format_spec(format_spec)?;
    let mut negative = value.is_negative();
    let abs = value.abs();

    let (int_digits, frac_digits, suffix) = match spec.kind {
        FormatType::Default => match spec.precision {
            Some(precision) => format_general(&abs, precision, 'e', spec.alternate, true),
            None => split_default_display(default_display),
        },
        FormatType::FixedLower | FormatType::FixedUpper => {
            let (i, f) = round_fixed(&abs, spec.precision.unwrap_or(6));
            (i, f, String::new())
        }
        FormatType::Percent => {
            let scaled = &abs * BigRational::from_integer(BigInt::from(100));
            let (i, f) = round_fixed(&scaled, spec.precision.unwrap_or(6));
            (i, f, "%".to_owned())
        }
        FormatType::ExpLower => format_scientific(&abs, spec.precision.unwrap_or(6), 'e'),
        FormatType::ExpUpper => format_scientific(&abs, spec.precision.unwrap_or(6), 'E'),
        FormatType::GeneralLower => format_general(
            &abs,
            spec.precision.unwrap_or(6),
            'e',
            spec.alternate,
            false,
        ),
        FormatType::GeneralUpper => format_general(
            &abs,
            spec.precision.unwrap_or(6),
            'E',
            spec.alternate,
            false,
        ),
    };

    if spec.coerce_neg_zero && all_zeros(&int_digits) && all_zeros(&frac_digits) {
        negative = false;
    }

    let sign_prefix = if negative {
        "-"
    } else {
        match spec.sign {
            Sign::Plus => "+",
            Sign::Space => " ",
            Sign::Minus => "",
        }
    };

    let tail = if !frac_digits.is_empty() {
        format!(".{frac_digits}{suffix}")
    } else if spec.alternate {
        format!(".{suffix}")
    } else {
        suffix
    };

    let body = if spec.zero_pad && spec.align.is_none() {
        let min_int_width = spec.width.saturating_sub(sign_prefix.len() + tail.len());
        let grouped_int = group_integer(&int_digits, spec.grouping, min_int_width);
        return Ok(format!("{sign_prefix}{grouped_int}{tail}"));
    } else {
        let grouped_int = group_integer(&int_digits, spec.grouping, 0);
        format!("{grouped_int}{tail}")
    };

    let total_chars = sign_prefix.chars().count() + body.chars().count();
    if total_chars >= spec.width {
        return Ok(format!("{sign_prefix}{body}"));
    }
    let pad = spec.width - total_chars;
    let align = spec.align.unwrap_or(Align::Right);
    let mut out = String::with_capacity(spec.width + 8);
    match align {
        Align::Left => {
            out.push_str(sign_prefix);
            out.push_str(&body);
            push_repeat(&mut out, spec.fill, pad);
        }
        Align::Right => {
            push_repeat(&mut out, spec.fill, pad);
            out.push_str(sign_prefix);
            out.push_str(&body);
        }
        Align::SignAware => {
            out.push_str(sign_prefix);
            push_repeat(&mut out, spec.fill, pad);
            out.push_str(&body);
        }
        Align::Center => {
            let left = pad / 2;
            let right = pad - left;
            push_repeat(&mut out, spec.fill, left);
            out.push_str(sign_prefix);
            out.push_str(&body);
            push_repeat(&mut out, spec.fill, right);
        }
    }
    Ok(out)
}

fn parse_format_spec(spec: &str) -> PyResult<FormatSpec> {
    let chars: Vec<char> = spec.chars().collect();
    let mut i = 0;
    let mut fill = ' ';
    let mut align = None;

    if chars.len() >= 2 && is_align(chars[1]) {
        fill = chars[0];
        align = parse_align(chars[1]);
        i = 2;
    } else if !chars.is_empty() && is_align(chars[0]) {
        align = parse_align(chars[0]);
        i = 1;
    }

    let sign = if i < chars.len() {
        match chars[i] {
            '+' => {
                i += 1;
                Sign::Plus
            }
            '-' => {
                i += 1;
                Sign::Minus
            }
            ' ' => {
                i += 1;
                Sign::Space
            }
            _ => Sign::Minus,
        }
    } else {
        Sign::Minus
    };

    let coerce_neg_zero = if i < chars.len() && chars[i] == 'z' {
        i += 1;
        true
    } else {
        false
    };

    let alternate = if i < chars.len() && chars[i] == '#' {
        i += 1;
        true
    } else {
        false
    };

    let zero_pad = if i < chars.len() && chars[i] == '0' {
        i += 1;
        true
    } else {
        false
    };

    let width = parse_uint(&chars, &mut i, MAX_FORMAT_WIDTH, spec)?;

    let grouping = if i < chars.len() && matches!(chars[i], ',' | '_') {
        let sep = chars[i];
        i += 1;
        Some(sep)
    } else {
        None
    };

    let precision = if i < chars.len() && chars[i] == '.' {
        i += 1;
        let start = i;
        let prec = parse_uint(&chars, &mut i, MAX_FORMAT_PRECISION, spec)?;
        if i == start {
            return Err(invalid_spec(spec));
        }
        Some(prec)
    } else {
        None
    };

    let kind = if i < chars.len() {
        let ty = chars[i];
        i += 1;
        if i != chars.len() {
            return Err(invalid_spec(spec));
        }
        match ty {
            'f' => FormatType::FixedLower,
            'F' => FormatType::FixedUpper,
            'e' => FormatType::ExpLower,
            'E' => FormatType::ExpUpper,
            'g' => FormatType::GeneralLower,
            'G' => FormatType::GeneralUpper,
            '%' => FormatType::Percent,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown format code '{ty}' for object of type 'symrs.Float'"
                )));
            }
        }
    } else {
        FormatType::Default
    };

    Ok(FormatSpec {
        fill,
        align,
        sign,
        coerce_neg_zero,
        alternate,
        zero_pad,
        width,
        grouping,
        precision,
        kind,
    })
}

fn parse_uint(chars: &[char], idx: &mut usize, limit: usize, spec: &str) -> PyResult<usize> {
    let mut value = 0usize;
    while *idx < chars.len() && chars[*idx].is_ascii_digit() {
        let digit = (chars[*idx] as u8 - b'0') as usize;
        value = value
            .checked_mul(10)
            .and_then(|v| v.checked_add(digit))
            .filter(|&v| v <= limit)
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "format width or precision exceeds limit {limit} in '{spec}'"
                ))
            })?;
        *idx += 1;
    }
    Ok(value)
}

fn is_align(ch: char) -> bool {
    matches!(ch, '<' | '>' | '=' | '^')
}

fn parse_align(ch: char) -> Option<Align> {
    match ch {
        '<' => Some(Align::Left),
        '>' => Some(Align::Right),
        '=' => Some(Align::SignAware),
        '^' => Some(Align::Center),
        _ => None,
    }
}

fn invalid_spec(spec: &str) -> pyo3::PyErr {
    PyValueError::new_err(format!(
        "Invalid format specifier '{spec}' for object of type 'symrs.Float'"
    ))
}

fn split_default_display(default_display: &str) -> (String, String, String) {
    let unsigned = default_display.strip_prefix('-').unwrap_or(default_display);
    match unsigned.split_once('.') {
        Some((int_part, frac_part)) => (int_part.to_owned(), frac_part.to_owned(), String::new()),
        None => (unsigned.to_owned(), String::new(), String::new()),
    }
}

fn round_fixed(abs: &BigRational, precision: usize) -> (String, String) {
    if abs.is_zero() {
        return ("0".to_owned(), "0".repeat(precision));
    }
    let scale = pow10(precision);
    let scaled = abs.numer() * scale;
    let rounded = div_round_half_even(&scaled, abs.denom());
    let digits = rounded.to_string();
    if precision == 0 {
        return (digits, String::new());
    }
    if digits.len() <= precision {
        let mut frac = String::with_capacity(precision);
        push_repeat(&mut frac, '0', precision - digits.len());
        frac.push_str(&digits);
        ("0".to_owned(), frac)
    } else {
        let split = digits.len() - precision;
        (digits[..split].to_owned(), digits[split..].to_owned())
    }
}

fn format_scientific(
    abs: &BigRational,
    precision: usize,
    exp_char: char,
) -> (String, String, String) {
    if abs.is_zero() {
        return (
            "0".to_owned(),
            "0".repeat(precision),
            format!("{exp_char}+00"),
        );
    }
    let sig = precision + 1;
    let (digits, exp) = round_significant(abs, sig);
    let int_part = digits[..1].to_owned();
    let frac_part = digits[1..].to_owned();
    (int_part, frac_part, format_exponent(exp_char, exp))
}

fn format_general(
    abs: &BigRational,
    precision: usize,
    exp_char: char,
    alternate: bool,
    keep_decimal_zero: bool,
) -> (String, String, String) {
    let sig = precision.max(1);
    if abs.is_zero() {
        let frac = if alternate {
            "0".repeat(sig - 1)
        } else if keep_decimal_zero {
            "0".to_owned()
        } else {
            String::new()
        };
        return ("0".to_owned(), frac, String::new());
    }
    let (digits, exp) = round_significant(abs, sig);
    if (-4..sig as i64).contains(&exp) {
        let (int_part, mut frac_part) = if exp >= 0 {
            let split = (exp + 1) as usize;
            (digits[..split].to_owned(), digits[split..].to_owned())
        } else {
            let mut frac = String::new();
            push_repeat(&mut frac, '0', (-exp - 1) as usize);
            frac.push_str(&digits);
            ("0".to_owned(), frac)
        };
        if !alternate {
            while frac_part.ends_with('0') {
                frac_part.pop();
            }
            if keep_decimal_zero && frac_part.is_empty() {
                frac_part.push('0');
            }
        }
        (int_part, frac_part, String::new())
    } else {
        let int_part = digits[..1].to_owned();
        let mut frac_part = digits[1..].to_owned();
        if !alternate {
            while frac_part.ends_with('0') {
                frac_part.pop();
            }
        }
        (int_part, frac_part, format_exponent(exp_char, exp))
    }
}

fn round_significant(abs: &BigRational, sig: usize) -> (String, i64) {
    let mut exp = floor_log10(abs);
    let shift = (sig as i64 - 1) - exp;
    let rounded = if shift >= 0 {
        let scaled = abs.numer() * pow10(shift as usize);
        div_round_half_even(&scaled, abs.denom())
    } else {
        let scaled_den = abs.denom() * pow10((-shift) as usize);
        div_round_half_even(abs.numer(), &scaled_den)
    };
    let limit = pow10(sig);
    let adjusted = if rounded >= limit {
        exp += 1;
        rounded / BigInt::from(10)
    } else {
        rounded
    };
    (adjusted.to_string(), exp)
}

fn floor_log10(abs: &BigRational) -> i64 {
    let num_bits = abs.numer().bits() as i64;
    let den_bits = abs.denom().bits() as i64;
    let mut exp = ((num_bits - den_bits) * 30_103) / 100_000;
    loop {
        let cmp_lo = compare_with_pow10(abs, exp);
        if cmp_lo == Ordering::Less {
            exp -= 1;
            continue;
        }
        let cmp_hi = compare_with_pow10(abs, exp + 1);
        if cmp_hi != Ordering::Less {
            exp += 1;
            continue;
        }
        return exp;
    }
}

fn compare_with_pow10(abs: &BigRational, exp: i64) -> Ordering {
    if exp >= 0 {
        abs.numer().cmp(&(abs.denom() * pow10(exp as usize)))
    } else {
        (abs.numer() * pow10((-exp) as usize)).cmp(abs.denom())
    }
}

fn div_round_half_even(numer: &BigInt, denom: &BigInt) -> BigInt {
    let (mut q, rem) = numer.div_rem(denom);
    let twice = &rem << 1_u32;
    match twice.cmp(denom) {
        Ordering::Greater => q += BigInt::one(),
        Ordering::Equal if q.is_odd() => q += BigInt::one(),
        _ => {}
    }
    q
}

fn pow10(exp: usize) -> BigInt {
    BigInt::from(10).pow(u32::try_from(exp).expect("exponent checked within format limits"))
}

fn format_exponent(exp_char: char, exp: i64) -> String {
    let sign = if exp < 0 { '-' } else { '+' };
    let mag = exp.unsigned_abs();
    format!("{exp_char}{sign}{mag:02}")
}

fn group_integer(digits: &str, grouping: Option<char>, min_width: usize) -> String {
    let Some(sep) = grouping else {
        if digits.len() >= min_width {
            return digits.to_owned();
        }
        let mut padded = String::with_capacity(min_width);
        push_repeat(&mut padded, '0', min_width - digits.len());
        padded.push_str(digits);
        return padded;
    };

    let mut rev = Vec::with_capacity(digits.len() + digits.len() / 3 + min_width);
    let bytes = digits.as_bytes();
    let mut group_len = 0usize;
    for &b in bytes.iter().rev() {
        if group_len == 3 {
            rev.push(sep as u8);
            group_len = 0;
        }
        rev.push(b);
        group_len += 1;
    }
    while rev.len() < min_width {
        if group_len == 3 {
            if rev.len() + 1 == min_width {
                rev.push(b'0');
                break;
            }
            rev.push(sep as u8);
            group_len = 0;
        }
        rev.push(b'0');
        group_len += 1;
    }
    rev.reverse();
    String::from_utf8(rev).expect("ASCII digits and separator")
}

fn all_zeros(s: &str) -> bool {
    s.bytes().all(|b| b == b'0')
}

fn push_repeat(out: &mut String, ch: char, count: usize) {
    for _ in 0..count {
        out.push(ch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt(num: i64, den: i64, spec: &str) -> String {
        let r = BigRational::new(BigInt::from(num), BigInt::from(den));
        let default = crate::core::float::decimal_string(&r, 24);
        format_rational(&r, spec, &default).unwrap()
    }

    #[test]
    fn standard_float_format_specs_match_python() {
        assert_eq!(fmt(1, 3, ".4f"), "0.3333");
        assert_eq!(fmt(1, 3, ".30f"), "0.333333333333333333333333333333");
        assert_eq!(fmt(1, 3, "10.3f"), "     0.333");
        assert_eq!(fmt(1, 3, "+010.2f"), "+000000.33");
        assert_eq!(fmt(1, 3, ".4e"), "3.3333e-01");
        assert_eq!(fmt(1, 3, ".4E"), "3.3333E-01");
        assert_eq!(fmt(1, 3, ".4g"), "0.3333");
        assert_eq!(fmt(1, 3, "g"), "0.333333");
        assert_eq!(fmt(1, 3, "f"), "0.333333");
        assert_eq!(fmt(1, 3, "e"), "3.333333e-01");
        assert_eq!(fmt(1, 3, ".2%"), "33.33%");
        assert_eq!(fmt(1234567, 100, ",.2f"), "12,345.67");
        assert_eq!(fmt(1234567, 100, "_.2f"), "12_345.67");
        assert_eq!(fmt(1, 3, "^12.3f"), "   0.333    ");
        assert_eq!(fmt(1, 3, "#.0f"), "0.");
        assert_eq!(fmt(-1, 100000, ".2f"), "-0.00");
        assert_eq!(fmt(-1, 100000, "z.2f"), "0.00");
        assert_eq!(fmt(5, 2, ".0f"), "2"); // round half to even
        assert_eq!(fmt(7, 2, ".0f"), "4"); // round half to even
        assert_eq!(fmt(9995, 1000, ".2f"), "10.00");
        assert_eq!(fmt(9995, 1000, ".2e"), "1.00e+01");
    }

    #[test]
    fn rejects_invalid_format_specs() {
        let r = BigRational::new(BigInt::from(1), BigInt::from(3));
        assert!(format_rational(&r, "s", "0.3333").is_err());
        assert!(format_rational(&r, "d", "0.3333").is_err());
        assert!(format_rational(&r, "bad", "0.3333").is_err());
        assert!(format_rational(&r, ".f", "0.3333").is_err());
    }
}
