//! Surface pretty-printer and stable serialization writer.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};

use crate::{DomainCondition, Expr, ExprView};

use super::{Budget, ExprIoError, ExprIoLimits, ExprIoResource};

/// Produces deterministic, parseable mathematical notation with default limits.
///
/// Names outside the conservative Unicode identifier grammar are quoted. Every
/// node's guards are written explicitly so parsing preserves guard placement.
///
/// # Errors
/// Returns an error if the expression exceeds the default output or traversal limits.
pub fn pretty_expr(expression: &Expr) -> Result<String, ExprIoError> {
    pretty_expr_with_limits(expression, ExprIoLimits::default())
}

/// Produces deterministic, parseable mathematical notation with explicit limits.
///
/// # Errors
/// Returns an error if the expression exceeds an output or traversal limit.
pub fn pretty_expr_with_limits(
    expression: &Expr,
    limits: ExprIoLimits,
) -> Result<String, ExprIoError> {
    let mut writer = Writer::new(limits);
    writer.write_surface_expr(expression, 0)?;
    Ok(writer.output)
}

/// Serializes an expression to the stable, lossless symrs-expr-v1 representation.
///
/// The encoding records node tags and each node's complete canonical guard list.
/// It preserves structural equality, not Arc pointer-sharing identity.
///
/// # Errors
/// Returns an error if the expression exceeds the default output or traversal limits.
pub fn serialize_expr(expression: &Expr) -> Result<String, ExprIoError> {
    serialize_expr_with_limits(expression, ExprIoLimits::default())
}

/// Serializes an expression to symrs-expr-v1 with explicit limits.
///
/// # Errors
/// Returns an error if the expression exceeds an output or traversal limit.
pub fn serialize_expr_with_limits(
    expression: &Expr,
    limits: ExprIoLimits,
) -> Result<String, ExprIoError> {
    let mut writer = Writer::new(limits);
    writer.push_str("symrs-expr-v1:")?;
    writer.write_serialized_expr(expression)?;
    Ok(writer.output)
}

struct Writer {
    output: String,
    budget: Budget,
}

impl Writer {
    fn new(limits: ExprIoLimits) -> Self {
        Self {
            output: String::new(),
            budget: Budget::new(limits),
        }
    }

    fn push_str(&mut self, value: &str) -> Result<(), ExprIoError> {
        let size = self.output.len().saturating_add(value.len());
        if size > self.budget.limits.max_bytes {
            return Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::OutputBytes,
                limit: self.budget.limits.max_bytes,
            });
        }
        self.output.push_str(value);
        Ok(())
    }

    fn push_char(&mut self, value: char) -> Result<(), ExprIoError> {
        let mut buffer = [0; 4];
        self.push_str(value.encode_utf8(&mut buffer))
    }

    fn push_bigint(&mut self, value: &BigInt) -> Result<(), ExprIoError> {
        let text = value.to_string();
        self.budget
            .check_integer_digits(text.len().saturating_sub(usize::from(value.is_negative())))?;
        self.push_str(&text)
    }

    fn push_quoted(&mut self, value: &str) -> Result<(), ExprIoError> {
        self.budget.check_string(value)?;
        self.push_char('"')?;
        for character in value.chars() {
            match character {
                '"' => self.push_str("\\\"")?,
                '\\' => self.push_str("\\\\")?,
                '\n' => self.push_str("\\n")?,
                '\r' => self.push_str("\\r")?,
                '\t' => self.push_str("\\t")?,
                value if value.is_control() => {
                    let escaped = format!("\\u{{{:x}}}", value as u32);
                    self.push_str(&escaped)?;
                }
                value => self.push_char(value)?,
            }
        }
        self.push_char('"')
    }

    fn write_name(&mut self, name: &str, quote_guard: bool) -> Result<(), ExprIoError> {
        self.budget.check_string(name)?;
        let mut characters = name.chars();
        let valid_start = characters
            .next()
            .is_some_and(|ch| ch == '_' || ch.is_alphabetic());
        let valid_rest = characters.all(|ch| ch == '_' || ch.is_alphanumeric());
        if valid_start && valid_rest && !(quote_guard && name == "guard") {
            self.push_str(name)
        } else {
            self.push_quoted(name)
        }
    }

    fn write_surface_expr(
        &mut self,
        expression: &Expr,
        parent_precedence: u8,
    ) -> Result<(), ExprIoError> {
        self.budget.enter()?;
        self.budget.bump_node()?;
        let has_guards = !expression.domain_conditions().is_empty();
        let precedence = if has_guards {
            4
        } else {
            surface_precedence(expression.view())
        };
        let parenthesize = precedence < parent_precedence;
        if parenthesize {
            self.push_char('(')?;
        }
        let result = if has_guards {
            self.push_str("guard(")?;
            self.write_surface_value(expression)?;
            self.push_str(",[")?;
            self.write_surface_conditions(expression.domain_conditions())?;
            self.push_str("])")
        } else {
            self.write_surface_value(expression)
        };
        if result.is_ok() && parenthesize {
            self.push_char(')')?;
        }
        self.budget.leave();
        result
    }

    fn write_surface_value(&mut self, expression: &Expr) -> Result<(), ExprIoError> {
        match expression.view() {
            ExprView::Rational(value) => self.write_rational(value),
            ExprView::Symbol(symbol) => self.write_name(symbol.name(), true),
            ExprView::Add(terms) => {
                for (index, term) in terms.iter().enumerate() {
                    self.write_surface_add_term(term, index == 0)?;
                }
                Ok(())
            }
            ExprView::Mul(factors) => self.write_surface_product(factors),
            ExprView::Pow { base, exponent } => {
                self.write_surface_expr(base, 4)?;
                self.push_char('^')?;
                self.push_bigint(exponent)
            }
            ExprView::RationalPow { base, exponent } => {
                self.write_name("rational_power", true)?;
                self.push_char('(')?;
                self.write_surface_expr(base, 0)?;
                self.push_char(',')?;
                self.write_rational(exponent)?;
                self.push_char(')')
            }
            ExprView::Function { function, args } => {
                if function.name() == "rational_power" {
                    self.push_quoted(function.name())?;
                } else {
                    self.write_name(function.name(), true)?;
                }
                self.push_char('(')?;
                self.write_surface_expr_list(args)?;
                self.push_char(')')
            }
        }
    }

    fn write_surface_add_term(&mut self, term: &Expr, first: bool) -> Result<(), ExprIoError> {
        let (coefficient, factors) = match term.view() {
            ExprView::Rational(value) => (value.clone(), None),
            ExprView::Mul(children) => match children.first().and_then(Expr::as_rational) {
                Some(value) if children.len() > 1 => (value.clone(), Some(&children[1..])),
                _ => (BigRational::one(), Some(std::slice::from_ref(term))),
            },
            _ => (BigRational::one(), Some(std::slice::from_ref(term))),
        };
        let negative = coefficient.is_negative();
        if negative {
            self.push_char('-')?;
        } else if !first {
            self.push_char('+')?;
        }
        let magnitude = coefficient.abs();
        match factors {
            None => self.write_rational(&magnitude),
            Some(factors) => {
                if !magnitude.is_one() {
                    self.write_rational(&magnitude)?;
                    self.push_char('*')?;
                }
                for (index, factor) in factors.iter().enumerate() {
                    if index > 0 {
                        self.push_char('*')?;
                    }
                    self.write_surface_expr(factor, 2)?;
                }
                Ok(())
            }
        }
    }

    fn write_surface_product(&mut self, factors: &[Expr]) -> Result<(), ExprIoError> {
        let mut start = 0;
        if let Some(coefficient) = factors.first().and_then(Expr::as_rational) {
            if coefficient.is_negative() {
                self.push_char('-')?;
            }
            let magnitude = coefficient.abs();
            if !magnitude.is_one() || factors.len() == 1 {
                self.write_rational(&magnitude)?;
                if factors.len() > 1 {
                    self.push_char('*')?;
                }
            }
            start = 1;
        }
        if start == factors.len() && start == 0 {
            self.push_char('1')?;
        }
        for (index, factor) in factors[start..].iter().enumerate() {
            if index > 0 {
                self.push_char('*')?;
            }
            self.write_surface_expr(factor, 2)?;
        }
        Ok(())
    }

    fn write_surface_expr_list(&mut self, expressions: &[Expr]) -> Result<(), ExprIoError> {
        for (index, expression) in expressions.iter().enumerate() {
            if index > 0 {
                self.push_char(',')?;
            }
            self.write_surface_expr(expression, 0)?;
        }
        Ok(())
    }

    fn write_surface_conditions(
        &mut self,
        conditions: &[DomainCondition],
    ) -> Result<(), ExprIoError> {
        for (index, condition) in conditions.iter().enumerate() {
            self.budget.bump_node()?;
            if index > 0 {
                self.push_char(',')?;
            }
            match condition {
                DomainCondition::NonZero(value) => {
                    self.push_str("nz(")?;
                    self.write_surface_expr(value, 0)?;
                    self.push_char(')')?;
                }
                DomainCondition::Predicate { name, args } => {
                    self.push_str("pred(")?;
                    self.push_quoted(name)?;
                    self.push_char(',')?;
                    self.push_char('[')?;
                    self.write_surface_expr_list(args)?;
                    self.push_str("])")?;
                }
            }
        }
        Ok(())
    }

    fn write_rational(&mut self, value: &BigRational) -> Result<(), ExprIoError> {
        self.push_bigint(value.numer())?;
        if !value.denom().is_one() {
            self.push_char('/')?;
            self.push_bigint(value.denom())?;
        }
        Ok(())
    }

    fn write_serialized_expr(&mut self, expression: &Expr) -> Result<(), ExprIoError> {
        self.budget.enter()?;
        self.budget.bump_node()?;
        let result = match expression.view() {
            ExprView::Rational(value) => {
                self.push_str("Q(")?;
                self.push_bigint(value.numer())?;
                self.push_char(',')?;
                self.push_bigint(value.denom())?;
                self.push_char(')')
            }
            ExprView::Symbol(symbol) => {
                self.push_str("S(")?;
                self.push_quoted(symbol.name())?;
                self.push_char(')')
            }
            ExprView::Add(children) => {
                self.push_char('A')?;
                self.write_serialized_expr_list(children)
            }
            ExprView::Mul(children) => {
                self.push_char('M')?;
                self.write_serialized_expr_list(children)
            }
            ExprView::Pow { base, exponent } => {
                self.push_str("P(")?;
                self.write_serialized_expr(base)?;
                self.push_char(',')?;
                self.push_bigint(exponent)?;
                self.push_char(')')
            }
            ExprView::RationalPow { base, exponent } => {
                self.push_str("RP(")?;
                self.write_serialized_expr(base)?;
                self.push_char(',')?;
                self.push_bigint(exponent.numer())?;
                self.push_char(',')?;
                self.push_bigint(exponent.denom())?;
                self.push_char(')')
            }
            ExprView::Function { function, args } => {
                self.push_str("F(")?;
                self.push_quoted(function.name())?;
                self.push_char(',')?;
                self.write_serialized_expr_list(args)?;
                self.push_char(')')
            }
        };
        if result.is_ok() {
            self.push_char('{')?;
            self.write_serialized_conditions(expression.domain_conditions())?;
            self.push_char('}')?;
        }
        self.budget.leave();
        result
    }

    fn write_serialized_expr_list(&mut self, expressions: &[Expr]) -> Result<(), ExprIoError> {
        self.push_char('[')?;
        for (index, expression) in expressions.iter().enumerate() {
            if index > 0 {
                self.push_char(',')?;
            }
            self.write_serialized_expr(expression)?;
        }
        self.push_char(']')
    }

    fn write_serialized_conditions(
        &mut self,
        conditions: &[DomainCondition],
    ) -> Result<(), ExprIoError> {
        for (index, condition) in conditions.iter().enumerate() {
            self.budget.bump_node()?;
            if index > 0 {
                self.push_char(',')?;
            }
            match condition {
                DomainCondition::NonZero(value) => {
                    self.push_str("NZ(")?;
                    self.write_serialized_expr(value)?;
                    self.push_char(')')?;
                }
                DomainCondition::Predicate { name, args } => {
                    self.push_str("PR(")?;
                    self.push_quoted(name)?;
                    self.push_char(',')?;
                    self.write_serialized_expr_list(args)?;
                    self.push_char(')')?;
                }
            }
        }
        Ok(())
    }
}

fn surface_precedence(view: ExprView<'_>) -> u8 {
    match view {
        ExprView::Add(_) => 1,
        ExprView::Mul(_) => 2,
        ExprView::Pow { .. } => 3,
        ExprView::RationalPow { .. } => 3,
        ExprView::Rational(_) | ExprView::Symbol(_) | ExprView::Function { .. } => 4,
    }
}
