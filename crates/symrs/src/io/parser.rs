//! Surface-grammar and versioned-format parsers.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use num_bigint::BigInt;
use num_rational::{BigRational, Ratio};
use num_traits::{One, Signed, ToPrimitive, Zero};
use rayon::prelude::*;
use symrs_core::PolyTermCoeff;

use crate::expr::ExprStructure;
use crate::math::calculus::{
    DERIVATIVE_FUNCTION_NAME, derivative_application, reciprocal_inverse_alias,
};
use crate::math::principal_power;
use crate::{DomainCondition, ExactConstant, Expr, ExprError, ExprView, FunctionSymbol, Symbol};

use super::mathematica::{
    APPLY, GUARD, NONZERO, PREDICATE, REAL_RATIONAL_POWER, SYMBOL, UNRESTRICTED, parse_escape,
    parse_head, parse_number, unrestricted,
};
use super::printer::serialize_expr_with_limits;
use super::{Budget, ExprIoError, ExprIoLimits, ExprIoResource, check_input_size};

/// Selects the expression syntax accepted by [`parse_expr_with`].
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

/// Grammar and resource policy for [`parse_expr_with`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ParseOptions {
    pub mode: ParseMode,
    pub limits: ExprIoLimits,
}

impl Default for ParseOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl ParseOptions {
    /// Use the standard grammar and conservative limits for untrusted input.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mode: ParseMode::Standard,
            limits: ExprIoLimits::untrusted(),
        }
    }

    #[must_use]
    pub const fn with_mode(self, mode: ParseMode) -> Self {
        Self { mode, ..self }
    }

    #[must_use]
    pub const fn with_limits(self, limits: ExprIoLimits) -> Self {
        Self { limits, ..self }
    }

    /// Use Mathematica syntax with exact decimal and scientific literals.
    /// Function applications remain symbolic.
    #[must_use]
    pub const fn mathematica() -> Self {
        Self::new().with_mode(ParseMode::Mathematica)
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
    parse_expr_with(input, ParseOptions::default())
}

/// Parses an expression using the selected grammar and resource limits.
///
/// # Errors
/// Returns an error for malformed syntax, invalid exact arithmetic, or exceeded
/// resource limits.
pub fn parse_expr_with(input: &str, options: ParseOptions) -> Result<Expr, ExprIoError> {
    let ParseOptions { mode, limits } = options;
    check_input_size(input, limits)?;
    let mut parser = Parser::new(input, limits, 0, mode);
    let expression = parser.parse_surface_expression()?;
    parser.skip_whitespace();
    if !parser.is_eof() {
        return Err(parser.invalid_syntax());
    }
    Ok(expression)
}

/// Tries to read an expanded polynomial at the start of an ergonomic expression.
///
/// Returns the canonical sum and bytes consumed, stopping before `,`, `)` or EOF.
/// This recognizes only large sums of explicitly multiplied ASCII names, positive
/// integer powers (`^` or `**`) and exact coefficients. Each distinct name is
/// resolved once, after recognition. `None` requests the caller's full parser,
/// including for valid input outside this bounded optimization.
pub fn try_parse_polynomial_sum(
    input: &str,
    resolve: impl FnMut(&str) -> Symbol,
) -> Option<(Expr, usize)> {
    let mut budget = Budget::new(ExprIoLimits::unbounded());
    PolynomialSum::parse(input, &mut budget, PolynomialSyntax::Ergonomic, resolve)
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
    deserialize_expr_with_limits(input, ExprIoLimits::untrusted())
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
    if !parser.is_canonical_value(&expression)? {
        return Err(ExprIoError::NonCanonicalSerialization);
    }
    let canonical = serialize_expr_with_limits(&expression, limits)?;
    if canonical != input {
        return Err(ExprIoError::NonCanonicalSerialization);
    }
    Ok(expression)
}

struct Parser<'a> {
    input: &'a str,
    position: usize,
    offset_base: usize,
    mode: ParseMode,
    budget: Budget,
    symbols: HashMap<&'a str, Expr>,
    powers: HashMap<(Symbol, u32), Expr>,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str, limits: ExprIoLimits, offset_base: usize, mode: ParseMode) -> Self {
        Self {
            input,
            position: 0,
            offset_base,
            mode,
            budget: Budget::new(limits),
            symbols: HashMap::new(),
            powers: HashMap::new(),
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
        let result = match self.polynomial_sum() {
            Some(sum) => Ok(sum),
            None => self.parse_surface_sum(),
        };
        self.budget.leave();
        result
    }

    fn polynomial_sum(&mut self) -> Option<Expr> {
        if self.mode != ParseMode::Standard {
            return None;
        }
        let (expression, consumed) = PolynomialSum::parse(
            &self.input[self.position..],
            &mut self.budget,
            PolynomialSyntax::Standard,
            |name| Symbol::new(name),
        )?;
        self.position += consumed;
        Some(expression)
    }

    fn parse_surface_sum(&mut self) -> Result<Expr, ExprIoError> {
        let mut terms = vec![self.parse_surface_product()?];
        loop {
            if self.eat('+') {
                terms.push(self.parse_surface_product()?);
            } else if self.eat('-') {
                let term = self.parse_surface_product()?;
                terms.push(Expr::mul([Expr::from_i64(-1), term]));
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
            self.construct(Expr::mul([Expr::from_i64(-1), expression]))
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

    fn make_mathematica_power(&mut self, base: Expr, exponent: Expr) -> Result<Expr, ExprIoError> {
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
                self.parse_surface_named(Cow::Owned(name), true)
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

    fn parse_mathematica_named(&mut self, name: Cow<'a, str>) -> Result<Expr, ExprIoError> {
        if !self.eat('[') {
            return match ExactConstant::from_name(&name) {
                Some(constant) => self.construct(Expr::exact_constant(constant)),
                None => self.symbol(name),
            };
        }
        let expression = match name.as_ref() {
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

    fn parse_surface_named(
        &mut self,
        name: Cow<'a, str>,
        quoted: bool,
    ) -> Result<Expr, ExprIoError> {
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
            let expression = self.make_real_rational_power(base, exponent)?;
            return self.construct(expression);
        }
        if self.eat('(') {
            let args = self.parse_surface_expression_list(')')?;
            self.expect(')')?;
            let inverse_head = match (name.as_ref(), args.len()) {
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
            self.symbol(name)
        }
    }

    fn symbol(&mut self, name: Cow<'a, str>) -> Result<Expr, ExprIoError> {
        let expression = match name {
            Cow::Borrowed(name) => self
                .symbols
                .entry(name)
                .or_insert_with(|| Expr::symbol(name))
                .clone(),
            Cow::Owned(name) => Expr::symbol(name),
        };
        self.construct(expression)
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
        let numerator = self.parse_unsigned_digits()?;
        let denominator = self
            .eat('/')
            .then(|| self.parse_unsigned_digits())
            .transpose()?;
        let value =
            SmallCoeff::parse(numerator, denominator, false).ok_or(ExprError::ZeroDenominator)?;
        self.construct(match value {
            SmallCoeff::Int(n) => Expr::from_i64(n),
            SmallCoeff::Big(r) => Expr::from_normalized_rational(r),
        })
    }

    fn parse_signed_integer(&mut self) -> Result<BigInt, ExprIoError> {
        self.skip_whitespace();
        let negative = if self.eat('-') {
            true
        } else {
            self.eat('+');
            false
        };
        let digits = self.parse_unsigned_digits()?;
        let value = decimal_integer(digits).ok_or_else(|| self.invalid_syntax())?;
        Ok(if negative { -value } else { value })
    }

    fn parse_unsigned_digits(&mut self) -> Result<&'a str, ExprIoError> {
        self.skip_whitespace();
        let start = self.position;
        while self
            .input
            .as_bytes()
            .get(self.position)
            .is_some_and(u8::is_ascii_digit)
        {
            self.position += 1;
        }
        let digits = self.position - start;
        if digits == 0 {
            return Err(self.invalid_syntax());
        }
        self.budget.check_integer_digits(digits)?;
        Ok(&self.input[start..self.position])
    }

    fn make_power(&mut self, base: Expr, exponent: BigInt) -> Result<Expr, ExprIoError> {
        if base.domain_conditions().is_empty()
            && let Some(symbol) = base.as_symbol()
            && let Some(power @ 1..=64) = exponent.to_u32()
        {
            let key = (symbol.clone(), power);
            let cached = self.powers.entry(key).or_insert_with(|| {
                Expr::pow(base, exponent).expect("a positive symbol power is defined")
            });
            return Ok(cached.clone());
        }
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

    fn parse_name_token(&mut self) -> Result<(Cow<'a, str>, bool), ExprIoError> {
        self.skip_whitespace();
        if self.peek() == Some('"') {
            Ok((Cow::Owned(self.parse_quoted_string()?), true))
        } else {
            Ok((self.parse_identifier()?, false))
        }
    }

    fn parse_identifier(&mut self) -> Result<Cow<'a, str>, ExprIoError> {
        let extra = match self.mode {
            ParseMode::Standard => '_',
            ParseMode::Mathematica | ParseMode::MathematicaRealRationalPowers => '$',
        };
        let start = self.position;
        let mut separators = 0;
        loop {
            if !self
                .peek()
                .is_some_and(|ch| ch == extra || ch.is_alphabetic())
            {
                return Err(self.invalid_syntax());
            }
            self.bump();
            while self
                .peek()
                .is_some_and(|ch| ch == extra || ch.is_alphanumeric())
            {
                self.bump();
            }
            self.check_parsed_string_size(self.position - start + separators)?;
            if !self.mode.uses_mathematica_syntax() || self.peek() != Some('`') {
                let name = &self.input[start..self.position];
                return Ok(if separators == 0 {
                    Cow::Borrowed(name)
                } else {
                    Cow::Owned(name.replace('`', "::"))
                });
            }
            self.bump();
            separators += 1;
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
                if component.bits() > (limit as u64).saturating_mul(3) {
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
        let structure = match self.bump() {
            Some('Q') => {
                self.expect('(')?;
                let numerator = self.parse_signed_integer()?;
                self.expect(',')?;
                let denominator = self.parse_signed_integer()?;
                self.expect(')')?;
                if denominator.is_zero() {
                    return Err(ExprError::ZeroDenominator.into());
                }
                ExprStructure::Rational(BigRational::new(numerator, denominator))
            }
            Some('S') => {
                self.expect('(')?;
                let name = self.parse_quoted_string()?;
                self.expect(')')?;
                ExprStructure::Symbol(Symbol::new(name))
            }
            Some('A') => {
                let children = self.parse_serialized_expression_list()?;
                ExprStructure::Add(children)
            }
            Some('M') => {
                let children = self.parse_serialized_expression_list()?;
                ExprStructure::Mul(children)
            }
            Some('P') => {
                self.expect('(')?;
                let base = self.parse_serialized_expr()?;
                self.expect(',')?;
                let exponent = self.parse_signed_integer()?;
                self.expect(')')?;
                self.check_numeric_power(&base, &exponent)?;
                ExprStructure::Pow { base, exponent }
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
                let exponent = BigRational::new(numerator, denominator);
                self.check_numeric_power(&base, exponent.numer())?;
                ExprStructure::RationalPow { base, exponent }
            }
            Some('F') => {
                self.expect('(')?;
                let function = self.parse_quoted_string()?;
                self.expect(',')?;
                let arguments = self.parse_serialized_expression_list()?;
                self.expect(')')?;
                ExprStructure::Function {
                    function: FunctionSymbol::new(function),
                    args: arguments,
                }
            }
            _ => return Err(self.invalid_syntax()),
        };
        self.expect('{')?;
        let conditions = self.parse_serialized_conditions()?;
        self.expect('}')?;
        Expr::from_structure(structure, conditions)
            .map_err(|_| ExprIoError::NonCanonicalSerialization)
    }

    fn is_canonical_value(&self, root: &Expr) -> Result<bool, ExprIoError> {
        #[allow(clippy::mutable_key_type)]
        let mut visited = HashSet::new();
        let mut stack = vec![root];
        while let Some(node) = stack.pop() {
            if !visited.insert(node) {
                continue;
            }
            for condition in node.domain_conditions() {
                match condition {
                    DomainCondition::NonZero(value) => stack.push(value),
                    DomainCondition::Predicate { args, .. } => stack.extend(args.iter()),
                }
            }
            match node.view() {
                ExprView::Rational(_) | ExprView::Symbol(_) => {}
                ExprView::Function { args, .. } => stack.extend(args.iter()),
                ExprView::Add(children) => {
                    stack.extend(children.iter());
                    let rebuilt = Expr::add(children.iter().map(Expr::without_conditions))
                        .without_conditions();
                    if rebuilt != node.without_conditions() {
                        return Ok(false);
                    }
                }
                ExprView::Mul(children) => {
                    stack.extend(children.iter());
                    let rebuilt = Expr::mul(children.iter().map(Expr::without_conditions))
                        .without_conditions();
                    if rebuilt != node.without_conditions() {
                        return Ok(false);
                    }
                }
                ExprView::Pow { base, exponent } => {
                    stack.push(base);
                    self.check_numeric_power(base, exponent)?;
                    let rebuilt = Expr::pow(base.without_conditions(), exponent.clone())?
                        .without_conditions();
                    if rebuilt != node.without_conditions() {
                        return Ok(false);
                    }
                }
                ExprView::RationalPow { base, exponent } => {
                    stack.push(base);
                    self.check_numeric_power(base, exponent.numer())?;
                    let rebuilt = Expr::pow_rational(base.without_conditions(), exponent.clone())?
                        .without_conditions();
                    if rebuilt != node.without_conditions() {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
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

const MIN_POLYNOMIAL_TERMS: usize = 64;
// Bound the dense scratch space even for untrusted sums of unrelated names.
const MAX_POLYNOMIAL_VARIABLES: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PolynomialSyntax {
    Standard,
    Ergonomic,
}

struct PolynomialTerm {
    exponents: [u32; MAX_POLYNOMIAL_VARIABLES],
    coefficient: SmallCoeff,
}

enum SmallCoeff {
    Int(i64),
    Big(BigRational),
}

impl SmallCoeff {
    // Both cursors supply nonempty, budget-checked ASCII digit runs.
    fn parse(numerator: &str, denominator: Option<&str>, negative: bool) -> Option<Self> {
        let divisor = denominator.map_or(Some(1), decimal_u64);
        let value = match (decimal_u64(numerator), divisor) {
            (_, Some(0)) => return None,
            (Some(n), Some(d)) => {
                let (n, d) = if d == 1 {
                    (n, d)
                } else {
                    Ratio::new(n, d).into_raw()
                };
                if d == 1 && negative && n == i64::MIN.unsigned_abs() {
                    return Some(Self::Int(i64::MIN));
                }
                if d == 1
                    && let Ok(v) = i64::try_from(n)
                {
                    Self::Int(v)
                } else {
                    Self::Big(BigRational::new_raw(n.into(), d.into()))
                }
            }
            (None, Some(1)) => Self::Big(BigRational::from_integer(decimal_integer(numerator)?)),
            _ => Self::from_rational(BigRational::new(
                decimal_integer(numerator)?,
                decimal_integer(denominator?)?,
            )),
        };
        Some(if negative { value.neg() } else { value })
    }

    fn from_rational(value: BigRational) -> Self {
        if value.denom().is_one()
            && let Some(n) = value.numer().to_i64()
        {
            Self::Int(n)
        } else {
            Self::Big(value)
        }
    }

    fn neg(self) -> Self {
        match self {
            Self::Int(n) => n.checked_neg().map_or_else(
                || Self::Big(BigRational::from_integer(-BigInt::from(n))),
                Self::Int,
            ),
            Self::Big(value) => Self::from_rational(-value),
        }
    }

    fn add_assign(&mut self, other: &Self) {
        *self = match (&*self, other) {
            (Self::Int(a), Self::Int(b)) => a.checked_add(*b).map_or_else(
                || Self::Big(BigRational::from_integer(BigInt::from(*a) + *b)),
                Self::Int,
            ),
            (Self::Int(n), Self::Big(r)) | (Self::Big(r), Self::Int(n)) => {
                Self::from_rational(r + BigInt::from(*n))
            }
            (Self::Big(a), Self::Big(b)) => Self::from_rational(a + b),
        };
    }

    fn is_zero(&self) -> bool {
        match self {
            Self::Int(n) => *n == 0,
            Self::Big(r) => r.is_zero(),
        }
    }
}

// Speculate on a private cursor and budget. On any miss the ordinary parser
// sees the original input and remains the sole source of diagnostics.
struct PolynomialSum<'a> {
    rest: &'a str,
    budget: Budget,
    syntax: PolynomialSyntax,
    indices: HashMap<&'a str, usize>,
    names: Vec<&'a str>,
    max_power: u32,
}

impl<'a> PolynomialSum<'a> {
    fn parse(
        input: &'a str,
        budget: &mut Budget,
        syntax: PolynomialSyntax,
        resolve: impl FnMut(&str) -> Symbol,
    ) -> Option<(Expr, usize)> {
        if input.len() < 2 * MIN_POLYNOMIAL_TERMS - 1 {
            return None;
        }
        let mut sum = Self {
            rest: input,
            budget: budget.clone(),
            syntax,
            indices: HashMap::new(),
            names: Vec::new(),
            max_power: 0,
        };
        sum.advance(0);
        let expression = sum.read_terms(resolve)?;
        *budget = sum.budget;
        Some((expression, input.len() - sum.rest.len()))
    }

    fn read_terms(&mut self, resolve: impl FnMut(&str) -> Symbol) -> Option<Expr> {
        let mut terms = Vec::new();
        let mut subtract = false;
        loop {
            terms.push(self.term(subtract)?);
            match self.rest.as_bytes().first() {
                Some(b'+') => subtract = false,
                Some(b'-') => subtract = true,
                Some(b',' | b')') | None => break,
                _ => return None,
            }
            self.advance(1);
        }
        if terms.len() < MIN_POLYNOMIAL_TERMS {
            return None;
        }
        self.budget.bump_node().ok()?;
        let variables: Vec<_> = self.names.iter().copied().map(resolve).collect();
        Some(self.assemble(&variables, &mut terms))
    }

    fn assemble(&self, variables: &[Symbol], terms: &mut [PolynomialTerm]) -> Expr {
        let mut order: Vec<_> = terms.iter_mut().collect();
        // Four bits per variable preserve lexicographic order for small powers.
        // Sort references rather than moving the exponent rows and rationals.
        if order.len() >= 4096 && self.max_power < 16 {
            order.par_sort_by_cached_key(|term| {
                term.exponents[..variables.len()]
                    .iter()
                    .fold(0u128, |key, &power| (key << 4) | u128::from(power))
            });
        } else {
            let arity = variables.len();
            order.sort_unstable_by(|a, b| a.exponents[..arity].cmp(&b.exponents[..arity]));
        }
        order.dedup_by(|next, previous| {
            if next.exponents != previous.exponents {
                return false;
            }
            previous.coefficient.add_assign(&next.coefficient);
            true
        });
        Expr::from_polynomial_coeff_terms(
            variables,
            order
                .iter()
                .filter(|term| !term.coefficient.is_zero())
                .map(|term| {
                    let coefficient = match &term.coefficient {
                        SmallCoeff::Int(n) => PolyTermCoeff::Int(*n),
                        SmallCoeff::Big(r) => PolyTermCoeff::Rational(r),
                    };
                    (&term.exponents[..variables.len()], coefficient)
                }),
        )
    }

    fn term(&mut self, mut negative: bool) -> Option<PolynomialTerm> {
        let mut exponents = [0; MAX_POLYNOMIAL_VARIABLES];
        let mut coefficient = None;
        let mut product = false;
        loop {
            let mut negate = false;
            while let Some(sign @ (b'+' | b'-')) = self.rest.as_bytes().first().copied() {
                negate ^= sign == b'-';
                self.advance(1);
            }
            if self.rest.as_bytes().first()?.is_ascii_digit() {
                if coefficient.is_some() {
                    return None;
                }
                let numerator = self.digits()?;
                let denominator = if self.eat(b'/') {
                    Some(self.digits()?)
                } else {
                    None
                };
                coefficient = Some((numerator, denominator));
            } else {
                self.symbol_power(&mut exponents)?;
            }
            self.budget.bump_node().ok()?;
            if negate {
                self.budget.bump_node().ok()?;
                negative = !negative;
            }
            if !self.eat(b'*') {
                break;
            }
            product = true;
        }
        if product {
            self.budget.bump_node().ok()?;
        }
        let coefficient = match coefficient {
            Some((numerator, denominator)) => SmallCoeff::parse(numerator, denominator, negative)?,
            None => SmallCoeff::Int(if negative { -1 } else { 1 }),
        };
        Some(PolynomialTerm {
            exponents,
            coefficient,
        })
    }

    fn symbol_power(&mut self, exponents: &mut [u32]) -> Option<()> {
        let first = *self.rest.as_bytes().first()?;
        if first != b'_' && !first.is_ascii_alphabetic() {
            return None;
        }
        let length = self
            .rest
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        let name = &self.rest[..length];
        self.budget.check_string(name).ok()?;
        self.advance(length);
        let index = *self.indices.entry(name).or_insert_with(|| {
            self.names.push(name);
            self.names.len() - 1
        });
        let slot = exponents.get_mut(index)?;
        let double_star = self.syntax == PolynomialSyntax::Ergonomic && self.rest.starts_with("**");
        if double_star {
            self.advance(2);
        }
        let power = if double_star || self.eat(b'^') {
            self.eat(b'+');
            let value = self.digits()?.parse::<u32>().ok()?;
            if value == 0 {
                // Even x^0 carries a nonzero domain condition.
                return None;
            }
            self.budget.bump_node().ok()?;
            value
        } else {
            1
        };
        *slot = slot.checked_add(power)?;
        self.max_power = self.max_power.max(*slot);
        Some(())
    }

    fn digits(&mut self) -> Option<&'a str> {
        let length = self.rest.bytes().take_while(u8::is_ascii_digit).count();
        if length == 0 {
            return None;
        }
        self.budget.check_integer_digits(length).ok()?;
        let digits = &self.rest[..length];
        self.advance(length);
        Some(digits)
    }

    fn eat(&mut self, byte: u8) -> bool {
        if self.rest.as_bytes().first() != Some(&byte) {
            return false;
        }
        self.advance(1);
        true
    }

    fn advance(&mut self, bytes: usize) {
        self.rest = &self.rest[bytes..];
        while self
            .rest
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_whitespace)
        {
            self.rest = &self.rest[1..];
        }
    }
}

fn decimal_u64(digits: &str) -> Option<u64> {
    digits.bytes().try_fold(0u64, |value, byte| {
        value.checked_mul(10)?.checked_add(u64::from(byte - b'0'))
    })
}

fn decimal_integer(digits: &str) -> Option<BigInt> {
    decimal_u64(digits)
        .map(BigInt::from)
        .or_else(|| BigInt::parse_bytes(digits.as_bytes(), 10))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn general_sum(input: &str, limits: ExprIoLimits) -> Result<Expr, ExprIoError> {
        check_input_size(input, limits)?;
        let mut parser = Parser::new(input, limits, 0, ParseMode::Standard);
        parser.budget.enter()?;
        let expression = parser.parse_surface_sum()?;
        parser.skip_whitespace();
        if !parser.is_eof() {
            return Err(parser.invalid_syntax());
        }
        Ok(expression)
    }

    fn assert_polynomial(input: &str) -> Expr {
        let limits = ExprIoLimits::default();
        let mut parser = Parser::new(input, limits, 0, ParseMode::Standard);
        let fast = parser.polynomial_sum().expect("expected polynomial sum");
        assert!(parser.is_eof());
        assert_eq!(fast, general_sum(input, limits).unwrap());
        fast
    }

    #[test]
    fn small_coefficients_promote_and_cancel_without_wrapping() {
        let mut sum = SmallCoeff::Int(i64::MAX);
        sum.add_assign(&SmallCoeff::Int(1));
        let magnitude = BigRational::from_integer(BigInt::from(1u64 << 63));
        assert!(matches!(&sum, SmallCoeff::Big(value) if value == &magnitude));
        let minimum = SmallCoeff::parse("9223372036854775808", None, true).unwrap();
        assert!(matches!(minimum, SmallCoeff::Int(i64::MIN)));
        sum.add_assign(&minimum);
        assert!(sum.is_zero());
        assert!(matches!(minimum.neg(), SmallCoeff::Big(value) if value == magnitude));

        let mut sum = SmallCoeff::Int(i64::MIN);
        sum.add_assign(&SmallCoeff::Int(-1));
        sum.add_assign(&SmallCoeff::Int(1));
        assert!(matches!(sum, SmallCoeff::Int(i64::MIN)));
    }

    #[test]
    fn small_coefficients_reduce_before_promotion() {
        let parse = |n, d| SmallCoeff::parse(n, Some(d), false);
        assert!(matches!(parse("00072", "12"), Some(SmallCoeff::Int(6))));
        assert!(matches!(
            parse("18446744073709551614", "2"),
            Some(SmallCoeff::Int(i64::MAX))
        ));
        assert!(parse("12", "000").is_none());
        let mut sum = parse("12", "18").unwrap();
        sum.add_assign(&parse("1", "3").unwrap());
        assert!(matches!(sum, SmallCoeff::Int(1)));
        let input = format!(
            "{}-9223372036854775808*x+9223372036854775807*x+x",
            "24/3*y-8*y+".repeat(32)
        );
        assert_eq!(assert_polynomial(&input), Expr::integer(0));
    }

    #[test]
    fn large_expanded_sum_matches_general_parser_in_and_out_of_parentheses() {
        let text = (0..5000)
            .map(|i| {
                format!(
                    "{}*z^{}*a^{}*b^{}*c^{}",
                    1 + i % 53,
                    1 + i % 10,
                    1 + i / 10 % 10,
                    1 + i / 100 % 10,
                    1 + i / 1000
                )
            })
            .collect::<Vec<_>>()
            .join("+\n");
        let expected = assert_polynomial(&text);
        assert_eq!(parse_expr(&format!("(({text}))")).unwrap(), expected);
        assert_eq!(
            parse_expr(&format!("f({text}, 2)")).unwrap(),
            Expr::apply("f", [expected, Expr::integer(2)])
        );
    }

    #[test]
    fn polynomial_collection_merges_repeated_factors_and_signed_rationals_exactly() {
        let text = "2*x+3*x-5*x+0*y+--3/4*a*a^2-3/4*a^3+-z+z+".repeat(10);
        assert_eq!(assert_polynomial(&format!("{text}0")), Expr::integer(0));
        let wide = format!("{text}-x^4294967295+18446744073709551616*x^73+2*x+3*x");
        assert_polynomial(&wide);
        let numbers = "1/2+".repeat(64);
        assert_eq!(assert_polynomial(&format!("{numbers}0")), Expr::integer(32));
    }

    #[test]
    fn only_mathematica_treats_bare_constant_names_as_exact_constants() {
        let text = format!("{}0", "pi+e+I+oo+Pi+E+".repeat(12));
        let standard = assert_polynomial(&text);
        let names = ["pi", "e", "I", "oo", "Pi", "E"];
        assert_eq!(
            standard,
            Expr::add(names.map(|name| Expr::mul([Expr::integer(12), Expr::symbol(name)])))
        );
        let constants = names.map(|name| {
            let atom = ExactConstant::from_name(name)
                .map_or_else(|| Expr::symbol(name), Expr::exact_constant);
            Expr::mul([Expr::integer(12), atom])
        });
        assert_eq!(
            parse_expr_with(&text, ParseOptions::mathematica()).unwrap(),
            Expr::add(constants)
        );
    }

    #[test]
    fn rejected_polynomial_suffixes_retain_conditions_and_diagnostics() {
        let prefix = "x^2+".repeat(64);
        let limits = ExprIoLimits::untrusted();
        for suffix in [
            "x^0",
            "0*x^-1",
            "guard(x,[nz(y)])^2",
            "2*(x+y)",
            "f(x)",
            "x^4294967295*x",
            "x^4294967296",
            "x/y",
            "x**2",
            "x+",
            "x^+",
            "2^65",
            "0^0",
            "1/0",
            "λ+?",
        ] {
            let input = format!("{prefix}{suffix}");
            let mut parser = Parser::new(&input, limits, 0, ParseMode::Standard);
            assert!(parser.polynomial_sum().is_none(), "{suffix}");
            let actual = parse_expr(&input);
            assert_eq!(actual, general_sum(&input, limits), "{suffix}");
            if matches!(suffix, "0*x^-1" | "guard(x,[nz(y)])^2") {
                assert!(!actual.unwrap().domain_conditions().is_empty());
            } else if suffix == "x^0" {
                assert!(actual.unwrap().domain_conditions().is_empty());
            }
        }
        assert_eq!(
            parse_expr(&format!("{prefix}x/y")),
            Err(ExprIoError::InvalidSyntax {
                offset: prefix.len() + 1
            })
        );
    }

    #[test]
    fn polynomial_budget_counts_source_nodes_even_when_they_cancel() {
        let input = ["-2*xy^02--2*xy^02"; 32].join("+");
        let exact = ExprIoLimits {
            max_nodes: 321,
            max_integer_digits: 2,
            max_string_bytes: 2,
            ..ExprIoLimits::default()
        };
        let mut parser = Parser::new(&input, exact, 0, ParseMode::Standard);
        assert_eq!(parser.polynomial_sum(), Some(Expr::integer(0)));
        assert_eq!(parser.budget.nodes.used(), exact.max_nodes);
        for limits in [
            exact,
            ExprIoLimits {
                max_nodes: 320,
                ..exact
            },
            ExprIoLimits {
                max_string_bytes: 1,
                ..exact
            },
            ExprIoLimits {
                max_integer_digits: 1,
                ..exact
            },
            ExprIoLimits {
                max_bytes: 50,
                ..exact
            },
        ] {
            assert_eq!(
                parse_expr_with(&input, ParseOptions::new().with_limits(limits)),
                general_sum(&input, limits)
            );
        }
    }

    #[test]
    fn ergonomic_prefix_resolution_is_once_per_name_and_may_merge_aliases() {
        let input = format!("{}a,tail", "a**2-b^2+".repeat(64));
        let mut resolved = Vec::new();
        let (expr, consumed) = try_parse_polynomial_sum(&input, |name| {
            resolved.push(name.to_owned());
            Symbol::new("ns::x")
        })
        .unwrap();
        assert_eq!(resolved, ["a", "b"]);
        assert_eq!(&input[consumed..], ",tail");
        assert_eq!(expr, Expr::symbol("ns::x"));
    }

    #[test]
    fn rational_powers_check_the_reduced_numerator_before_folding() {
        assert!(
            parse_expr_with(
                "2^65",
                ParseOptions::mathematica().with_limits(ExprIoLimits::unbounded())
            )
            .is_ok()
        );
        for text in ["2^65", "rational_power(4,65/2)", "rational_power(4,-65/2)"] {
            assert!(matches!(
                parse_expr_with(
                    text,
                    ParseOptions::new()
                        .with_limits(ExprIoLimits::unbounded().with_max_numeric_power_exponent(64))
                ),
                Err(ExprIoError::ResourceLimit {
                    resource: ExprIoResource::NumericPowerExponent,
                    limit: 64,
                })
            ));
        }
        let limits = ExprIoLimits {
            max_numeric_power_exponent: 3,
            ..ExprIoLimits::default()
        };
        assert_eq!(
            parse_expr_with(
                "rational_power(4,6/4)",
                ParseOptions::new().with_limits(limits)
            )
            .unwrap(),
            Expr::integer(8)
        );
        assert!(
            parse_expr_with(
                "rational_power(x,5/2)",
                ParseOptions::new().with_limits(limits)
            )
            .is_ok()
        );
        for fraction in ["5,2", "-5,2", "4,1"] {
            let payload = format!("symrs-expr-v1:RP(Q(4,1){{}},{fraction}){{}}");
            assert!(matches!(
                deserialize_expr_with_limits(&payload, limits),
                Err(ExprIoError::ResourceLimit {
                    resource: ExprIoResource::NumericPowerExponent,
                    limit: 3,
                })
            ));
        }
    }
}
