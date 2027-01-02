//! Small infix parser behind the ergonomic `E(...)` entry point.
//!
//! The kernel parser is deliberately conservative and has no division operator.
//! This parser is a strict superset for user-facing input: it accepts `/`, both
//! `^` and `**` for powers, decimal literals, and multi-argument applications.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_traits::ToPrimitive;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::{Expr, Symbol};

use crate::core::float::parse_decimal;
use crate::support::{expression_power, symrs_error};

/// Parses an ergonomic infix expression into a canonical [`Expr`].
pub(crate) fn parse(source: &str) -> PyResult<Expr> {
    let mut parser = Parser::new(source);
    let expression = parser.expression()?;
    if parser.peek().is_some() {
        return Err(parser.error("unexpected trailing input"));
    }
    Ok(expression)
}

fn negate(expression: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression])
}

fn inverse(expression: Expr) -> PyResult<Expr> {
    Expr::pow(expression, -1).map_err(symrs_error)
}

enum Frame {
    Group,
    Call(String, Vec<Expr>),
    Sum(Vec<Expr>, bool),
    Product(Vec<Expr>, bool),
    Negate,
    Power(Expr),
}

struct Parser<'a> {
    source: &'a str,
    position: usize,
    symbols: HashMap<&'a str, Expr>,
    powers: HashMap<(Symbol, u32), Expr>,
}

impl<'a> Parser<'a> {
    fn new(source: &'a str) -> Self {
        Self {
            source,
            position: 0,
            symbols: HashMap::new(),
            powers: HashMap::new(),
        }
    }

    fn error(&self, message: &str) -> PyErr {
        PyValueError::new_err(format!("{message} at byte {}", self.position))
    }

    fn skip_whitespace(&mut self) {
        while self
            .source
            .as_bytes()
            .get(self.position)
            .is_some_and(u8::is_ascii_whitespace)
        {
            self.position += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_whitespace();
        self.source.as_bytes().get(self.position).copied()
    }

    fn eat(&mut self, byte: u8) -> bool {
        if self.peek() == Some(byte) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn expression(&mut self) -> PyResult<Expr> {
        self.parse_frames(true)
    }

    // A group or argument starts a new sum; signs and powers bind inside its product.
    fn parse_frames(&mut self, optimize: bool) -> PyResult<Expr> {
        let mut frames = Vec::new();
        let mut start_sum = true;
        'operand: loop {
            symrs::check_cancelled().map_err(symrs_error)?;
            let mut value = if start_sum
                && optimize
                && let Some(sum) = self.polynomial_sum()
            {
                sum
            } else {
                if start_sum {
                    frames.push(Frame::Sum(Vec::new(), false));
                    frames.push(Frame::Product(Vec::new(), false));
                }
                let Some(base) = self.primary(&mut frames)? else {
                    start_sum = true;
                    continue;
                };
                base
            };

            start_sum = false;
            loop {
                symrs::check_cancelled().map_err(symrs_error)?;
                if self.eat(b'^') || self.eat_double_star() {
                    frames.push(Frame::Power(value));
                    continue 'operand;
                }
                match frames.pop() {
                    None => return Ok(value),
                    Some(Frame::Negate) => value = negate(value),
                    Some(Frame::Power(base)) => value = self.power(base, value)?,
                    Some(Frame::Group) => {
                        if !self.eat(b')') {
                            return Err(self.error("expected ')'"));
                        }
                    }
                    Some(Frame::Call(name, mut args)) => {
                        args.push(value);
                        if self.eat(b',') {
                            frames.push(Frame::Call(name, args));
                            start_sum = true;
                            continue 'operand;
                        }
                        if !self.eat(b')') {
                            return Err(self.error("expected ',' or ')'"));
                        }
                        value = Expr::apply(name, args);
                    }
                    Some(Frame::Product(mut factors, divide)) => {
                        if divide {
                            value = inverse(value)?;
                        }
                        let next = match self.peek() {
                            Some(op @ (b'*' | b'/')) => {
                                self.position += 1;
                                Some(op == b'/')
                            }
                            Some(b'(' | b'a'..=b'z' | b'A'..=b'Z' | b'_') => Some(false),
                            _ => None,
                        };
                        if let Some(divide) = next {
                            factors.push(value);
                            frames.push(Frame::Product(factors, divide));
                            continue 'operand;
                        }
                        if !factors.is_empty() || !value.domain_conditions().is_empty() {
                            factors.push(value);
                            value = Expr::mul(factors);
                        }
                    }
                    Some(Frame::Sum(mut terms, subtract)) => {
                        if subtract {
                            value = negate(value);
                        }
                        if let Some(op @ (b'+' | b'-')) = self.peek() {
                            self.position += 1;
                            terms.push(value);
                            frames.push(Frame::Sum(terms, op == b'-'));
                            frames.push(Frame::Product(Vec::new(), false));
                            continue 'operand;
                        }
                        if !terms.is_empty() || !value.domain_conditions().is_empty() {
                            terms.push(value);
                            value = Expr::add(terms);
                        }
                    }
                }
            }
        }
    }

    fn polynomial_sum(&mut self) -> Option<Expr> {
        let input = &self.source[self.position..];
        let (sum, consumed) = symrs::io::try_parse_polynomial_sum(input, |name| {
            Symbol::new(super::symbols::resolve_application(name))
        })?;
        self.position += consumed;
        Some(sum)
    }

    fn eat_double_star(&mut self) -> bool {
        if !self.source[self.position..].starts_with("**") {
            return false;
        }
        self.position += 2;
        true
    }

    fn power(&mut self, base: Expr, exponent: Expr) -> PyResult<Expr> {
        if base.domain_conditions().is_empty()
            && exponent.domain_conditions().is_empty()
            && let Some(symbol) = base.as_symbol()
            && let Some(value) = exponent.as_rational().filter(|value| value.is_integer())
            && let Some(power @ 1..=64) = value.numer().to_u32()
        {
            let key = (symbol.clone(), power);
            let cached = self.powers.entry(key).or_insert_with(|| {
                Expr::pow(base, power).expect("a positive symbol power is defined")
            });
            return Ok(cached.clone());
        }
        expression_power(base, exponent)
    }

    fn primary(&mut self, frames: &mut Vec<Frame>) -> PyResult<Option<Expr>> {
        while let Some(sign @ (b'+' | b'-')) = self.peek() {
            symrs::check_cancelled().map_err(symrs_error)?;
            self.position += 1;
            if sign == b'-' {
                frames.push(Frame::Negate);
            }
        }
        match self.peek() {
            Some(b'(') => {
                self.position += 1;
                frames.push(Frame::Group);
                Ok(None)
            }
            Some(byte) if byte.is_ascii_digit() || byte == b'.' => self.number().map(Some),
            Some(byte) if byte.is_ascii_alphabetic() || byte == b'_' => self.identifier(frames),
            _ => Err(self.error("expected an expression")),
        }
    }

    fn number(&mut self) -> PyResult<Expr> {
        let start = self.position;
        let bytes = self.source.as_bytes();
        let mut decimal = false;
        while let Some(&byte) = bytes.get(self.position) {
            if byte.is_ascii_digit() {
                self.position += 1;
            } else if byte == b'.' && !decimal {
                decimal = true;
                self.position += 1;
            } else {
                break;
            }
        }
        if matches!(bytes.get(self.position), Some(b'e' | b'E')) {
            decimal = true;
            self.position += 1;
            if matches!(bytes.get(self.position), Some(b'+' | b'-')) {
                self.position += 1;
            }
            while bytes.get(self.position).is_some_and(u8::is_ascii_digit) {
                self.position += 1;
            }
        }
        let text = &self.source[start..self.position];
        if decimal {
            return Ok(Expr::from_normalized_rational(parse_decimal(text)?));
        }
        let integer = text
            .parse::<u64>()
            .map(BigInt::from)
            .or_else(|_| text.parse::<BigInt>())
            .map_err(|_| self.error("invalid integer literal"))?;
        Ok(Expr::integer(integer))
    }

    fn identifier(&mut self, frames: &mut Vec<Frame>) -> PyResult<Option<Expr>> {
        let start = self.position;
        let bytes = self.source.as_bytes();
        loop {
            while bytes
                .get(self.position)
                .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
            {
                self.position += 1;
            }
            if bytes.get(self.position..self.position + 2) != Some(b"::") {
                break;
            }
            self.position += 2;
            if !bytes
                .get(self.position)
                .is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'_')
            {
                return Err(self.error("expected an identifier after namespace separator"));
            }
        }
        let name = &self.source[start..self.position];
        if !self.eat(b'(') {
            let symbol = self
                .symbols
                .entry(name)
                .or_insert_with(|| Expr::symbol(super::symbols::resolve_application(name)));
            return Ok(Some(symbol.clone()));
        }
        let name = super::symbols::resolve_application(name);
        if self.eat(b')') {
            return Ok(Some(Expr::apply(name, Vec::new())));
        }
        frames.push(Frame::Call(name, Vec::new()));
        Ok(None)
    }
}

/// Parses an ergonomic infix expression, ignoring a trailing `= 0` equation tail.
pub(crate) fn parse_equation(source: &str) -> PyResult<Expr> {
    let trimmed = source.trim();
    match trimmed.split_once('=') {
        Some((left, right)) => {
            let left = parse(left.trim())?;
            let right = parse(right.trim())?;
            Ok(Expr::add([left, negate(right)]))
        }
        None => parse(trimmed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deeply_nested_groups_signs_and_powers_use_heap_frames() {
        let nested = format!("{}x{}", "(".repeat(5000), ")".repeat(5000));
        assert_eq!(parse(&nested).unwrap(), Expr::symbol("x"));
        assert_eq!(
            parse(&format!("{}1", "-".repeat(5000))).unwrap(),
            Expr::integer(1)
        );
        assert_eq!(
            parse(&format!("{}1", "1^".repeat(5000))).unwrap(),
            Expr::integer(1)
        );
    }

    #[test]
    fn implicit_products_calls_and_signed_powers_preserve_precedence() {
        assert_eq!(
            parse("2x(x, f(), -2^3**2)(y + 1)").unwrap(),
            parse("2 * x(x, f(), -512) * (y+1)").unwrap()
        );
        assert_eq!(parse("2^-2^2").unwrap(), Expr::rational(1, 16).unwrap());
        assert_eq!(
            parse("2x + 3(x+y)").unwrap(),
            parse("2*x + 3*(x+y)").unwrap()
        );
    }

    #[test]
    fn expanded_sums_match_ergonomic_precedence_and_exact_coefficients() {
        let input = (1..=2048)
            .map(|i| format!("-{i}/3*x**{}*y^{}", 1 + i % 97, 1 + i / 97))
            .collect::<Vec<_>>()
            .join(" + ");
        let mut reference = Parser::new(&input);
        let expected = reference.parse_frames(false).unwrap();
        assert_eq!(reference.position, input.len());
        assert_eq!(parse(&input).unwrap(), expected);
        assert_eq!(parse(&format!("(({input}))")).unwrap(), expected);
        assert_eq!(parse_equation(&format!("{input} = 0")).unwrap(), expected);
    }

    #[test]
    fn polynomial_misses_preserve_ergonomic_powers_division_and_namespaces() {
        let prefix = "x**2+".repeat(64);
        for suffix in [
            "x^0",
            "x^-1",
            "x/y",
            "x^2**3",
            "2/3^2",
            "x^(2*(y/y))",
            "(x*(y/y))**2",
            "2*(x+y)",
            "f(x,y)",
            "ns::x^2",
            "pi+e+I+oo",
            "1e-3*x",
            "18446744073709551616*x",
        ] {
            let input = format!("{prefix}{suffix}");
            let expected = Parser::new(&input).parse_frames(false).unwrap();
            let actual = parse(&input).unwrap();
            assert_eq!(actual, expected, "{suffix}");
            if suffix.contains("y/y") || matches!(suffix, "x^-1" | "x/y") {
                assert!(!actual.domain_conditions().is_empty(), "{suffix}");
            }
        }
    }

    #[test]
    fn polynomial_misses_preserve_late_syntax_errors() {
        Python::initialize();
        let prefix = "2*x+".repeat(64);
        for suffix in ["x^", "x**", "0^0", "1/0", "1e-", "ns::", "f(x,", "?"] {
            let input = format!("{prefix}{suffix}");
            let expected = Parser::new(&input).parse_frames(false).unwrap_err();
            let actual = parse(&input).unwrap_err();
            assert_eq!(actual.to_string(), expected.to_string(), "{suffix}");
        }
    }

    #[test]
    fn guarded_singletons_normalize_child_conditions_at_the_same_boundary() {
        for text in ["g(y/y)", "(x*(y/y))^2", "(x*(y/y))**2"] {
            let singleton = parse(text).unwrap();
            let wrapped = parse(&format!("1*{text}+0")).unwrap();
            assert_eq!(singleton, wrapped, "{text}");
            assert!(!singleton.domain_conditions().is_empty());
        }
    }

    #[test]
    fn powers_retain_guards_from_both_operands_after_folding() {
        for operator in ["^", "**"] {
            assert_eq!(
                parse(&format!("2{operator}(x/x)")).unwrap(),
                parse("2 * (x/x)").unwrap()
            );
            assert_eq!(
                parse(&format!("(4 * (y/y)){operator}((x/x)/2)")).unwrap(),
                parse("2 * (x/x) * (y/y)").unwrap()
            );
        }
    }

    #[test]
    fn scientific_notation_is_an_exact_coefficient() {
        let x = Expr::symbol("x");
        assert_eq!(
            parse("1e-3 + x").unwrap(),
            Expr::rational(1, 1000).unwrap() + x
        );
        assert_eq!(parse(".25E+2").unwrap(), Expr::integer(25));
        Python::initialize();
        assert!(parse("1e-").is_err());
        assert!(parse("1e1000000000").is_err());
    }
}
