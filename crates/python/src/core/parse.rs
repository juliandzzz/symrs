//! Small infix parser behind the ergonomic `E(...)` entry point.
//!
//! The kernel parser is deliberately conservative and has no division operator.
//! This parser is a strict superset for user-facing input: it accepts `/`, both
//! `^` and `**` for powers, decimal literals, and multi-argument applications.

use num_bigint::BigInt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Expr;

use crate::core::float::parse_decimal;
use crate::support::symrs_error;

/// Parses an ergonomic infix expression into a canonical [`Expr`].
pub(crate) fn parse(source: &str) -> PyResult<Expr> {
    let mut parser = Parser {
        source: source.as_bytes(),
        position: 0,
    };
    let expression = parser.expression()?;
    parser.skip_whitespace();
    if parser.position != parser.source.len() {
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

fn apply_power(base: Expr, exponent: Expr) -> PyResult<Expr> {
    if let Some(value) = exponent.as_rational() {
        if value.denom() == &BigInt::from(1) {
            return Expr::pow(base, value.numer().clone()).map_err(symrs_error);
        }
        return Expr::pow_rational(base, value.clone()).map_err(symrs_error);
    }
    Ok(symrs::math::real_power(base, exponent))
}

struct Parser<'a> {
    source: &'a [u8],
    position: usize,
}

impl Parser<'_> {
    fn error(&self, message: &str) -> PyErr {
        PyValueError::new_err(format!("{message} at byte {}", self.position))
    }

    fn skip_whitespace(&mut self) {
        while self.position < self.source.len() && self.source[self.position].is_ascii_whitespace()
        {
            self.position += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_whitespace();
        self.source.get(self.position).copied()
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
        let mut terms = vec![self.term()?];
        loop {
            match self.peek() {
                Some(b'+') => {
                    self.position += 1;
                    terms.push(self.term()?);
                }
                Some(b'-') => {
                    self.position += 1;
                    terms.push(negate(self.term()?));
                }
                _ => break,
            }
        }
        Ok(Expr::add(terms))
    }

    fn term(&mut self) -> PyResult<Expr> {
        let mut factors = vec![self.unary()?];
        loop {
            match self.peek() {
                Some(b'*') => {
                    if self.source.get(self.position + 1) == Some(&b'*') {
                        return Err(self.error("unexpected '**'"));
                    }
                    self.position += 1;
                    factors.push(self.unary()?);
                }
                Some(b'/') => {
                    self.position += 1;
                    factors.push(inverse(self.unary()?)?);
                }
                _ => break,
            }
        }
        Ok(Expr::mul(factors))
    }

    fn unary(&mut self) -> PyResult<Expr> {
        match self.peek() {
            Some(b'-') => {
                self.position += 1;
                Ok(negate(self.unary()?))
            }
            Some(b'+') => {
                self.position += 1;
                self.unary()
            }
            _ => self.power(),
        }
    }

    fn power(&mut self) -> PyResult<Expr> {
        let base = self.primary()?;
        if self.peek() == Some(b'^') {
            self.position += 1;
            return apply_power(base, self.unary()?);
        }
        if self.peek() == Some(b'*') && self.source.get(self.position + 1) == Some(&b'*') {
            self.position += 2;
            return apply_power(base, self.unary()?);
        }
        Ok(base)
    }

    fn primary(&mut self) -> PyResult<Expr> {
        match self.peek() {
            Some(b'(') => {
                self.position += 1;
                let inner = self.expression()?;
                if !self.eat(b')') {
                    return Err(self.error("expected ')'"));
                }
                Ok(inner)
            }
            Some(byte) if byte.is_ascii_digit() || byte == b'.' => self.number(),
            Some(byte) if byte.is_ascii_alphabetic() || byte == b'_' => self.identifier(),
            _ => Err(self.error("expected an expression")),
        }
    }

    fn number(&mut self) -> PyResult<Expr> {
        let start = self.position;
        let mut decimal = false;
        while self.position < self.source.len() {
            let byte = self.source[self.position];
            if byte.is_ascii_digit() {
                self.position += 1;
            } else if byte == b'.' && !decimal {
                decimal = true;
                self.position += 1;
            } else {
                break;
            }
        }
        if self
            .source
            .get(self.position)
            .is_some_and(|byte| matches!(byte, b'e' | b'E'))
        {
            decimal = true;
            self.position += 1;
            if self
                .source
                .get(self.position)
                .is_some_and(|byte| matches!(byte, b'+' | b'-'))
            {
                self.position += 1;
            }
            while self
                .source
                .get(self.position)
                .is_some_and(u8::is_ascii_digit)
            {
                self.position += 1;
            }
        }
        let text = std::str::from_utf8(&self.source[start..self.position])
            .expect("only ASCII number syntax was scanned");
        if decimal {
            return Ok(Expr::from_normalized_rational(parse_decimal(text)?));
        }
        let integer: BigInt = text
            .parse()
            .map_err(|_| self.error("invalid integer literal"))?;
        Ok(Expr::integer(integer))
    }

    fn identifier(&mut self) -> PyResult<Expr> {
        let start = self.position;
        loop {
            while self.position < self.source.len()
                && (self.source[self.position].is_ascii_alphanumeric()
                    || self.source[self.position] == b'_')
            {
                self.position += 1;
            }
            if self.source.get(self.position..self.position + 2) != Some(b"::") {
                break;
            }
            self.position += 2;
            if !self
                .source
                .get(self.position)
                .is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'_')
            {
                return Err(self.error("expected an identifier after namespace separator"));
            }
        }
        let name = std::str::from_utf8(&self.source[start..self.position])
            .map_err(|_| self.error("invalid symbol"))?;
        if !self.eat(b'(') {
            return Ok(Expr::symbol(super::symbols::resolve_application(name)));
        }
        let name = super::symbols::resolve_application(name);
        let mut args = Vec::new();
        if self.eat(b')') {
            return Ok(Expr::apply(name, args));
        }
        loop {
            args.push(self.expression()?);
            if self.eat(b',') {
                continue;
            }
            if self.eat(b')') {
                break;
            }
            return Err(self.error("expected ',' or ')'"));
        }
        Ok(Expr::apply(name, args))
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
