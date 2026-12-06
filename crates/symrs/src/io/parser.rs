//! Surface-grammar and versioned-format parsers.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::math::calculus::{
    DERIVATIVE_FUNCTION_NAME, derivative_application, reciprocal_inverse_alias,
};
use crate::math::principal_power;
use crate::{DomainCondition, ExactConstant, Expr, ExprError};

use super::mathematica::{
    APPLY, GUARD, NONZERO, PREDICATE, REAL_RATIONAL_POWER, SYMBOL, UNRESTRICTED, parse_escape,
    parse_head, parse_number, unrestricted,
};
use super::printer::serialize_expr_with_limits;
use super::{Budget, ExprIoError, ExprIoLimits, ExprIoResource, check_input_size};

/// Selects the expression syntax accepted by [`parse_expr_with_mode`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ParseMode {
    /// The conservative exact CAS grammar used by [`parse_expr`].
    #[default]
    Standard,
    /// Mathematica-style expressions with exact arithmetic and symbolic applications.
    Mathematica,
    /// Mathematica syntax for text explicitly authored with real rational powers.
    MathematicaRealRationalPowers,
}

impl ParseMode {
    fn uses_mathematica_syntax(self) -> bool {
        self != Self::Standard
    }
}

/// Parses the conservative human-readable expression grammar with default limits.
///
/// Unknown function names remain symbolic; this function does not evaluate them.
///
/// # Errors
/// Returns an error for malformed syntax, undefined exact powers, or exceeded
/// default resource limits.
pub fn parse_expr(input: &str) -> Result<Expr, ExprIoError> {
    parse_expr_with_limits(input, ExprIoLimits::default())
}

/// Parses the conservative human-readable expression grammar with explicit limits.
///
/// # Errors
/// Returns an error for malformed syntax, undefined exact powers, or exceeded
/// resource limits.
pub fn parse_expr_with_limits(input: &str, limits: ExprIoLimits) -> Result<Expr, ExprIoError> {
    parse_surface(input, ParseMode::Standard, limits)
}

/// Parses an expression in the requested grammar with default resource limits.
///
/// # Errors
/// Returns an error for malformed syntax, invalid exact arithmetic, or exceeded
/// resource limits.
pub fn parse_expr_with_mode(input: &str, mode: ParseMode) -> Result<Expr, ExprIoError> {
    parse_surface(input, mode, ExprIoLimits::default())
}

/// Parses Mathematica-style arithmetic, constants, contexts, and function applications.
///
/// Decimal and scientific literals are read as exact rationals. Applications are
/// symbolic; this is not a Wolfram Language evaluator.
///
/// # Errors
/// Returns an error for malformed syntax, invalid exact arithmetic, or exceeded
/// resource limits.
pub fn parse_mathematica(input: &str) -> Result<Expr, ExprIoError> {
    parse_expr_with_mode(input, ParseMode::Mathematica)
}

/// Deserializes the stable, lossless symrs-expr-v1 representation with defaults.
///
/// Input is treated as untrusted. The decoder rejects non-canonical encodings
/// rather than silently normalizing or dropping structural distinctions.
///
/// # Errors
/// Returns an error for malformed/unsupported encodings, invalid expressions,
/// non-canonical encodings, or exceeded default resource limits.
pub fn deserialize_expr(input: &str) -> Result<Expr, ExprIoError> {
    deserialize_expr_with_limits(input, ExprIoLimits::default())
}

/// Deserializes symrs-expr-v1 with explicit limits.
///
/// # Errors
/// Returns an error for malformed/unsupported encodings, invalid expressions,
/// non-canonical encodings, or exceeded resource limits.
pub fn deserialize_expr_with_limits(
    input: &str,
    limits: ExprIoLimits,
) -> Result<Expr, ExprIoError> {
    check_input_size(input, limits)?;
    let Some(body) = input.strip_prefix("symrs-expr-v1:") else {
        if input.starts_with("symrs-expr-v") {
            return Err(ExprIoError::UnsupportedVersion);
        }
        return Err(ExprIoError::InvalidSyntax { offset: 0 });
    };
    let prefix_len = input.len() - body.len();
    let mut parser = Parser::new(body, limits, prefix_len, ParseMode::Standard);
    let expression = parser.parse_serialized_expr()?;
    parser.skip_whitespace();
    if !parser.is_eof() {
        return Err(parser.invalid_syntax());
    }
    let canonical = serialize_expr_with_limits(&expression, limits)?;
    if canonical != input {
        return Err(ExprIoError::NonCanonicalSerialization);
    }
    Ok(expression)
}

fn parse_surface(input: &str, mode: ParseMode, limits: ExprIoLimits) -> Result<Expr, ExprIoError> {
    check_input_size(input, limits)?;
    let mut parser = Parser::new(input, limits, 0, mode);
    let expression = parser.parse_surface_expression()?;
    parser.skip_whitespace();
    if !parser.is_eof() {
        return Err(parser.invalid_syntax());
    }
    Ok(expression)
}

struct Parser<'a> {
    input: &'a str,
    position: usize,
    offset_base: usize,
    mode: ParseMode,
    budget: Budget,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str, limits: ExprIoLimits, offset_base: usize, mode: ParseMode) -> Self {
        Self {
            input,
            position: 0,
            offset_base,
            mode,
            budget: Budget::new(limits),
        }
    }

    fn is_eof(&self) -> bool {
        self.position == self.input.len()
    }

    fn peek(&self) -> Option<char> {
        self.input.get(self.position..)?.chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let character = self.peek()?;
        self.position += character.len_utf8();
        Some(character)
    }

    fn skip_whitespace(&mut self) {
        while self.peek().is_some_and(char::is_whitespace) {
            self.bump();
        }
    }

    fn eat(&mut self, expected: char) -> bool {
        self.skip_whitespace();
        if self.peek() == Some(expected) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: char) -> Result<(), ExprIoError> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(self.invalid_syntax())
        }
    }

    fn invalid_syntax(&self) -> ExprIoError {
        ExprIoError::InvalidSyntax {
            offset: self.offset_base.saturating_add(self.position),
        }
    }

    fn parse_surface_expression(&mut self) -> Result<Expr, ExprIoError> {
        self.budget.enter()?;
        let result = self.parse_surface_sum();
        self.budget.leave();
        result
    }

    fn parse_surface_sum(&mut self) -> Result<Expr, ExprIoError> {
        let mut terms = vec![self.parse_surface_product()?];
        loop {
            if self.eat('+') {
                terms.push(self.parse_surface_product()?);
            } else if self.eat('-') {
                let term = self.parse_surface_product()?;
                terms.push(Expr::mul([Expr::integer(-1), term]));
            } else {
                break;
            }
        }
        if terms.len() == 1 {
            Ok(terms.pop().expect("one parsed term"))
        } else {
            self.construct(Expr::add(terms))
        }
    }

    fn parse_surface_product(&mut self) -> Result<Expr, ExprIoError> {
        let mut factors = vec![self.parse_surface_unary()?];
        loop {
            if self.eat('*') || self.starts_implicit_factor() {
                factors.push(self.parse_surface_unary()?);
            } else if self.mode.uses_mathematica_syntax() && self.eat('/') {
                let denominator = self.parse_surface_unary()?;
                if denominator.as_rational().is_some_and(Zero::is_zero) {
                    return Err(ExprError::ZeroDenominator.into());
                }
                factors.push(self.make_power(denominator, BigInt::from(-1))?);
            } else {
                break;
            }
        }
        if factors.len() == 1 {
            Ok(factors.pop().expect("one parsed factor"))
        } else {
            self.construct(Expr::mul(factors))
        }
    }

    fn starts_implicit_factor(&self) -> bool {
        self.mode.uses_mathematica_syntax()
            && self.peek().is_some_and(|ch| {
                ch == '('
                    || ch == '$'
                    || ch.is_alphabetic()
                    || ((ch.is_ascii_digit() || ch == '.')
                        && self.input[..self.position]
                            .ends_with(|ch: char| ch.is_whitespace() || matches!(ch, ')' | ']')))
            })
    }

    fn parse_surface_unary(&mut self) -> Result<Expr, ExprIoError> {
        let mut negative = false;
        loop {
            if self.eat('+') {
                continue;
            }
            if self.eat('-') {
                negative = !negative;
                continue;
            }
            break;
        }
        let expression = self.parse_surface_power()?;
        if negative {
            self.construct(Expr::mul([Expr::integer(-1), expression]))
        } else {
            Ok(expression)
        }
    }

    fn parse_surface_power(&mut self) -> Result<Expr, ExprIoError> {
        let base = self.parse_surface_primary()?;
        if !self.eat('^') {
            return Ok(base);
        }
        let result = if self.mode.uses_mathematica_syntax() {
            self.budget.enter()?;
            let exponent = self.parse_surface_unary();
            self.budget.leave();
            self.make_mathematica_power(base, exponent?)?
        } else {
            let exponent = self.parse_signed_integer()?;
            self.make_power(base, exponent)?
        };
        self.construct(result)
    }

    fn make_mathematica_power(&self, base: Expr, exponent: Expr) -> Result<Expr, ExprIoError> {
        let Some(value) = exponent.as_rational() else {
            return Ok(Expr::apply("Power", [base, exponent]));
        };
        if value.is_integer() {
            return Ok(self
                .make_power(base, value.to_integer())?
                .with_conditions(exponent.domain_conditions().iter().cloned()));
        }
        if self.mode == ParseMode::MathematicaRealRationalPowers {
            return self.make_real_rational_power(base, exponent);
        }
        if base.as_rational().is_none() {
            return Ok(Expr::apply("Power", [base, exponent]));
        }
        self.check_numeric_power(&base, value.numer())?;
        principal_power(base, exponent).map_err(|error| match error {
            crate::math::ComplexBranchError::Expression(error) => error.into(),
            crate::math::ComplexBranchError::DivisionByZero => ExprError::UndefinedZeroPower.into(),
            _ => self.invalid_syntax(),
        })
    }

    fn make_real_rational_power(&self, base: Expr, exponent: Expr) -> Result<Expr, ExprIoError> {
        let power = exponent
            .as_rational()
            .ok_or_else(|| self.invalid_syntax())?;
        self.check_numeric_power(&base, power.numer())?;
        Ok(Expr::pow_rational(base, power.clone())?
            .with_conditions(exponent.domain_conditions().iter().cloned()))
    }

    fn parse_surface_primary(&mut self) -> Result<Expr, ExprIoError> {
        self.skip_whitespace();
        match self.peek() {
            Some('(') => {
                self.bump();
                let expression = self.parse_surface_expression()?;
                self.expect(')')?;
                Ok(expression)
            }
            Some(ch)
                if self.mode.uses_mathematica_syntax() && (ch.is_ascii_digit() || ch == '.') =>
            {
                let (number, bytes) =
                    parse_number(&self.input[self.position..], self.position, &self.budget)?;
                self.position += bytes;
                self.construct(number)
            }
            Some(ch)
                if self.mode.uses_mathematica_syntax() && (ch.is_alphabetic() || ch == '$') =>
            {
                let name = self.parse_identifier()?;
                self.parse_mathematica_named(name)
            }
            Some('"') if self.mode == ParseMode::Standard => {
                let name = self.parse_quoted_string()?;
                self.parse_surface_named(name, true)
            }
            Some(ch) if self.mode == ParseMode::Standard && ch.is_ascii_digit() => {
                self.parse_surface_number()
            }
            Some(ch) if self.mode == ParseMode::Standard && (ch == '_' || ch.is_alphabetic()) => {
                let name = self.parse_identifier()?;
                self.parse_surface_named(name, false)
            }
            _ => Err(self.invalid_syntax()),
        }
    }

    fn parse_mathematica_named(&mut self, name: String) -> Result<Expr, ExprIoError> {
        if !self.eat('[') {
            let expression = ExactConstant::from_name(&name)
                .map_or_else(|| Expr::symbol(name), Expr::exact_constant);
            return self.construct(expression);
        }
        let expression = match name.as_str() {
            GUARD => return self.parse_guard('{', '}', ']'),
            UNRESTRICTED => unrestricted(&self.parse_surface_expression()?)?,
            SYMBOL => Expr::symbol(self.parse_quoted_string()?),
            REAL_RATIONAL_POWER => {
                let base = self.parse_surface_expression()?;
                self.expect(',')?;
                let exponent = self.parse_surface_expression()?;
                self.make_real_rational_power(base, exponent)?
            }
            APPLY => {
                let head = self.parse_quoted_string()?;
                let args = if self.eat(',') {
                    self.parse_surface_expression_list(']')?
                } else {
                    Vec::new()
                };
                Expr::apply(head, args)
            }
            _ => {
                let args = self.parse_surface_expression_list(']')?;
                self.expect(']')?;
                if name == DERIVATIVE_FUNCTION_NAME
                    && let [order] = args.as_slice()
                    && self.eat('[')
                {
                    let function = self.parse_surface_expression()?;
                    self.expect(']')?;
                    self.expect('[')?;
                    let argument = self.parse_surface_expression()?;
                    self.expect(']')?;
                    let derivative = derivative_application(order.clone(), function, argument)
                        .ok_or_else(|| self.invalid_syntax())?;
                    return self.construct(derivative);
                }
                if name == "Power"
                    && let [base, exponent] = args.as_slice()
                {
                    let result = self.make_mathematica_power(base.clone(), exponent.clone())?;
                    return self.construct(result);
                }
                return self.construct(Expr::apply(parse_head(&name, args.len()), args));
            }
        };
        self.expect(']')?;
        self.construct(expression)
    }

    fn parse_surface_named(&mut self, name: String, quoted: bool) -> Result<Expr, ExprIoError> {
        if !quoted && name == "guard" && self.eat('(') {
            return self.parse_guard('[', ']', ')');
        }
        if !quoted && name == "rational_power" && self.eat('(') {
            let base = self.parse_surface_expression()?;
            self.expect(',')?;
            let exponent = self.parse_surface_expression()?;
            self.expect(')')?;
            if !exponent.domain_conditions().is_empty() {
                return Err(self.invalid_syntax());
            }
            let Some(exponent) = exponent.as_rational().cloned() else {
                return Err(self.invalid_syntax());
            };
            let expression = if exponent.denom().is_one() {
                self.make_power(base, exponent.numer().clone())?
            } else {
                Expr::pow_rational(base, exponent)?
            };
            return self.construct(expression);
        }
        if self.eat('(') {
            let args = self.parse_surface_expression_list(')')?;
            self.expect(')')?;
            let inverse_head = match (name.as_str(), args.len()) {
                ("arcsin", 1) => Some("ArcSin"),
                ("arccos", 1) => Some("ArcCos"),
                ("arctan", 1 | 2) => Some("ArcTan"),
                ("arcsinh", 1) => Some("ArcSinh"),
                ("arccosh", 1) => Some("ArcCosh"),
                ("arctanh", 1) => Some("ArcTanh"),
                (name, arity) => reciprocal_inverse_alias(name, arity),
            };
            if !quoted && let Some(head) = inverse_head {
                let expression =
                    crate::math::rubi_function(head, args).map_err(|_| self.invalid_syntax())?;
                return self.construct(expression);
            }
            self.construct(Expr::apply(name, args))
        } else {
            self.construct(Expr::symbol(name))
        }
    }

    fn parse_guard(
        &mut self,
        list_open: char,
        list_close: char,
        close: char,
    ) -> Result<Expr, ExprIoError> {
        let mut expression = self.parse_surface_expression()?;
        self.expect(',')?;
        self.expect(list_open)?;
        let conditions = self.parse_surface_conditions(list_close)?;
        self.expect(list_close)?;
        self.expect(close)?;
        for condition in conditions {
            expression = expression.with_domain_condition(condition);
        }
        Ok(expression)
    }

    fn parse_surface_conditions(
        &mut self,
        closing: char,
    ) -> Result<Vec<DomainCondition>, ExprIoError> {
        let (open, close, list_open, list_close, nonzero, predicate) = match self.mode {
            ParseMode::Standard => ('(', ')', '[', ']', "nz", "pred"),
            ParseMode::Mathematica | ParseMode::MathematicaRealRationalPowers => {
                ('[', ']', '{', '}', NONZERO, PREDICATE)
            }
        };
        let mut conditions = Vec::new();
        if self.peek() == Some(closing) {
            return Ok(conditions);
        }
        loop {
            self.budget.bump_node()?;
            let (name, quoted) = self.parse_name_token()?;
            if quoted || !self.eat(open) {
                return Err(self.invalid_syntax());
            }
            if name == nonzero {
                let expression = self.parse_surface_expression()?;
                self.expect(close)?;
                conditions.push(DomainCondition::NonZero(expression));
            } else if name == predicate {
                let predicate = self.parse_quoted_string()?;
                self.expect(',')?;
                self.expect(list_open)?;
                let args = self.parse_surface_expression_list(list_close)?;
                self.expect(list_close)?;
                self.expect(close)?;
                conditions.push(DomainCondition::predicate(predicate, args));
            } else {
                return Err(self.invalid_syntax());
            }
            if !self.eat(',') {
                break;
            }
        }
        Ok(conditions)
    }

    fn parse_surface_expression_list(&mut self, closing: char) -> Result<Vec<Expr>, ExprIoError> {
        self.skip_whitespace();
        let mut expressions = Vec::new();
        if self.peek() == Some(closing) {
            return Ok(expressions);
        }
        loop {
            expressions.push(self.parse_surface_expression()?);
            if !self.eat(',') {
                break;
            }
        }
        Ok(expressions)
    }

    fn parse_surface_number(&mut self) -> Result<Expr, ExprIoError> {
        let numerator = self.parse_unsigned_integer()?;
        if self.eat('/') {
            let denominator = self.parse_unsigned_integer()?;
            self.construct(Expr::rational(numerator, denominator)?)
        } else {
            self.construct(Expr::integer(numerator))
        }
    }

    fn parse_signed_integer(&mut self) -> Result<BigInt, ExprIoError> {
        self.skip_whitespace();
        let negative = if self.eat('-') {
            true
        } else {
            self.eat('+');
            false
        };
        let value = self.parse_unsigned_integer()?;
        Ok(if negative { -value } else { value })
    }

    fn parse_unsigned_integer(&mut self) -> Result<BigInt, ExprIoError> {
        self.skip_whitespace();
        let start = self.position;
        while self
            .peek()
            .is_some_and(|character| character.is_ascii_digit())
        {
            self.bump();
        }
        let digits = self.position - start;
        if digits == 0 {
            return Err(self.invalid_syntax());
        }
        self.budget.check_integer_digits(digits)?;
        BigInt::parse_bytes(&self.input.as_bytes()[start..self.position], 10)
            .ok_or_else(|| self.invalid_syntax())
    }

    fn make_power(&self, base: Expr, exponent: BigInt) -> Result<Expr, ExprIoError> {
        self.check_numeric_power(&base, &exponent)?;
        Ok(Expr::pow(base, exponent)?)
    }

    fn check_numeric_power(&self, base: &Expr, exponent: &BigInt) -> Result<(), ExprIoError> {
        if let Some(value) = base.as_rational()
            && !value.is_zero()
            && (value.numer().abs() != BigInt::one() || value.denom() != &BigInt::one())
            && exponent.magnitude() > &self.budget.limits.max_numeric_power_exponent.into()
        {
            return Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::NumericPowerExponent,
                limit: self.budget.limits.max_numeric_power_exponent as usize,
            });
        }
        Ok(())
    }

    fn parse_name_token(&mut self) -> Result<(String, bool), ExprIoError> {
        self.skip_whitespace();
        if self.peek() == Some('"') {
            Ok((self.parse_quoted_string()?, true))
        } else {
            Ok((self.parse_identifier()?, false))
        }
    }

    fn parse_identifier(&mut self) -> Result<String, ExprIoError> {
        let extra = match self.mode {
            ParseMode::Standard => '_',
            ParseMode::Mathematica | ParseMode::MathematicaRealRationalPowers => '$',
        };
        let mut result = String::new();
        loop {
            if !self
                .peek()
                .is_some_and(|ch| ch == extra || ch.is_alphabetic())
            {
                return Err(self.invalid_syntax());
            }
            let start = self.position;
            self.bump();
            while self
                .peek()
                .is_some_and(|ch| ch == extra || ch.is_alphanumeric())
            {
                self.bump();
            }
            result.push_str(&self.input[start..self.position]);
            self.check_parsed_string_size(result.len())?;
            if !self.mode.uses_mathematica_syntax() || self.peek() != Some('`') {
                return Ok(result);
            }
            self.bump();
            result.push_str("::");
        }
    }

    fn parse_quoted_string(&mut self) -> Result<String, ExprIoError> {
        self.expect('"')?;
        let mut result = String::new();
        loop {
            let Some(character) = self.bump() else {
                return Err(self.invalid_syntax());
            };
            match character {
                '"' => return Ok(result),
                '\\' => {
                    let Some(escaped) = self.bump() else {
                        return Err(self.invalid_syntax());
                    };
                    match escaped {
                        '"' => result.push('"'),
                        '\\' => result.push('\\'),
                        'n' => result.push('\n'),
                        'r' => result.push('\r'),
                        't' => result.push('\t'),
                        '0' => result.push('\0'),
                        'u' => result.push(self.parse_unicode_escape()?),
                        ':' if self.mode.uses_mathematica_syntax() => {
                            let (ch, bytes) =
                                parse_escape(&self.input[self.position..], self.position)?;
                            self.position += bytes;
                            result.push(ch);
                        }
                        _ => return Err(self.invalid_syntax()),
                    }
                }
                value if value.is_control() => return Err(self.invalid_syntax()),
                value => result.push(value),
            }
            self.check_parsed_string_size(result.len())?;
        }
    }

    fn parse_unicode_escape(&mut self) -> Result<char, ExprIoError> {
        self.expect('{')?;
        let start = self.position;
        while self.peek().is_some_and(|ch| ch.is_ascii_hexdigit()) {
            self.bump();
        }
        if self.position == start {
            return Err(self.invalid_syntax());
        }
        let value = u32::from_str_radix(&self.input[start..self.position], 16)
            .map_err(|_| self.invalid_syntax())?;
        self.expect('}')?;
        char::from_u32(value).ok_or_else(|| self.invalid_syntax())
    }

    fn check_parsed_string_size(&self, size: usize) -> Result<(), ExprIoError> {
        if size > self.budget.limits.max_string_bytes {
            return Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::StringBytes,
                limit: self.budget.limits.max_string_bytes,
            });
        }
        Ok(())
    }

    fn construct(&mut self, expression: Expr) -> Result<Expr, ExprIoError> {
        self.budget.bump_node()?;
        if self.mode.uses_mathematica_syntax()
            && let Some(number) = expression.as_rational()
        {
            for component in [number.numer(), number.denom()] {
                let limit = self.budget.limits.max_integer_digits;
                if component.bits() > limit as u64 * 3 {
                    let digits = component.to_str_radix(10).trim_start_matches('-').len();
                    self.budget.check_integer_digits(digits)?;
                }
            }
        }
        Ok(expression)
    }

    fn parse_serialized_expr(&mut self) -> Result<Expr, ExprIoError> {
        self.budget.enter()?;
        self.budget.bump_node()?;
        let result = self.parse_serialized_node();
        self.budget.leave();
        result
    }

    fn parse_serialized_node(&mut self) -> Result<Expr, ExprIoError> {
        self.skip_whitespace();
        let expression = match self.bump() {
            Some('Q') => {
                self.expect('(')?;
                let numerator = self.parse_signed_integer()?;
                self.expect(',')?;
                let denominator = self.parse_signed_integer()?;
                self.expect(')')?;
                Expr::rational(numerator, denominator)?
            }
            Some('S') => {
                self.expect('(')?;
                let name = self.parse_quoted_string()?;
                self.expect(')')?;
                Expr::symbol(name)
            }
            Some('A') => {
                let children = self.parse_serialized_expression_list()?;
                Expr::add(children)
            }
            Some('M') => {
                let children = self.parse_serialized_expression_list()?;
                Expr::mul(children)
            }
            Some('P') => {
                self.expect('(')?;
                let base = self.parse_serialized_expr()?;
                self.expect(',')?;
                let exponent = self.parse_signed_integer()?;
                self.expect(')')?;
                self.make_power(base, exponent)?
            }
            Some('R') => {
                self.expect('P')?;
                self.expect('(')?;
                let base = self.parse_serialized_expr()?;
                self.expect(',')?;
                let numerator = self.parse_signed_integer()?;
                self.expect(',')?;
                let denominator = self.parse_signed_integer()?;
                self.expect(')')?;
                if denominator.is_zero() {
                    return Err(ExprError::ZeroDenominator.into());
                }
                Expr::pow_rational(base, BigRational::new(numerator, denominator))?
            }
            Some('F') => {
                self.expect('(')?;
                let function = self.parse_quoted_string()?;
                self.expect(',')?;
                let arguments = self.parse_serialized_expression_list()?;
                self.expect(')')?;
                Expr::apply(function, arguments)
            }
            _ => return Err(self.invalid_syntax()),
        };
        self.expect('{')?;
        let conditions = self.parse_serialized_conditions()?;
        self.expect('}')?;
        Ok(conditions.into_iter().fold(expression, |value, condition| {
            value.with_domain_condition(condition)
        }))
    }

    fn parse_serialized_expression_list(&mut self) -> Result<Vec<Expr>, ExprIoError> {
        self.expect('[')?;
        let mut expressions = Vec::new();
        if !self.eat(']') {
            loop {
                expressions.push(self.parse_serialized_expr()?);
                if self.eat(']') {
                    break;
                }
                self.expect(',')?;
            }
        }
        Ok(expressions)
    }

    fn parse_serialized_conditions(&mut self) -> Result<Vec<DomainCondition>, ExprIoError> {
        let mut conditions = Vec::new();
        if self.peek() == Some('}') {
            return Ok(conditions);
        }
        loop {
            self.budget.bump_node()?;
            let condition = if self.input[self.position..].starts_with("NZ") {
                self.position += 2;
                self.expect('(')?;
                let expression = self.parse_serialized_expr()?;
                self.expect(')')?;
                DomainCondition::NonZero(expression)
            } else if self.input[self.position..].starts_with("PR") {
                self.position += 2;
                self.expect('(')?;
                let name = self.parse_quoted_string()?;
                self.expect(',')?;
                let arguments = self.parse_serialized_expression_list()?;
                self.expect(')')?;
                DomainCondition::predicate(name, arguments)
            } else {
                return Err(self.invalid_syntax());
            };
            conditions.push(condition);
            if !self.eat(',') {
                break;
            }
        }
        Ok(conditions)
    }
}
