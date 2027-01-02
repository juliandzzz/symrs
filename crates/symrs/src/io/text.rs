//! Configurable display and Mathematica text rendering.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::math::calculus::DERIVATIVE_FUNCTION_NAME;
use crate::{DomainCondition, ExactConstant, Expr, ExprView};

use super::mathematica::{
    APPLY, GUARD, NONZERO, PREDICATE, REAL_RATIONAL_POWER, SYMBOL, UNRESTRICTED, print_head,
    print_name,
};

/// Controls presentation in [`format_expr`].
#[derive(Clone, Debug, Eq, PartialEq)]
#[must_use]
pub struct FormatOptions {
    show_namespaces: bool,
    multiplication_operator: String,
    num_exp_as_superscript: bool,
    number_thousands_separator: Option<char>,
}

impl Default for FormatOptions {
    fn default() -> Self {
        Self {
            show_namespaces: true,
            multiplication_operator: "*".to_owned(),
            num_exp_as_superscript: false,
            number_thousands_separator: None,
        }
    }
}

impl FormatOptions {
    /// Starts with the default display conventions.
    pub fn new() -> Self {
        Self::default()
    }

    /// Keeps full names by default; `false` shows only the final name component.
    pub fn show_namespaces(mut self, show: bool) -> Self {
        self.show_namespaces = show;
        self
    }

    /// Sets the literal text between factors (default `"*"`).
    pub fn multiplication_operator(mut self, operator: impl Into<String>) -> Self {
        self.multiplication_operator = operator.into();
        self
    }

    /// Enables Unicode superscripts for integer exponents from −99 through 99.
    pub fn num_exp_as_superscript(mut self, enabled: bool) -> Self {
        self.num_exp_as_superscript = enabled;
        self
    }

    /// Groups integer digits in threes, including within exact fractions.
    pub fn number_thousands_separator(mut self, separator: Option<char>) -> Self {
        self.number_thousands_separator = separator;
        self
    }
}

/// Formats the value of an expression for display, without domain conditions.
/// This is presentation text, not a serialization format.
#[must_use]
pub fn format_expr(expression: &Expr, options: &FormatOptions) -> String {
    render(expression, Style::Display(options))
}

/// Prints canonical Mathematica-style expressions, using square-bracket applications
/// and backtick-delimited contexts. CAS-specific guards and names that are not valid
/// Mathematica identifiers use explicit `CAS` context applications.
#[must_use]
pub fn to_mathematica(expression: &Expr) -> String {
    render(expression, Style::Mathematica)
}

#[derive(Clone, Copy)]
enum Style<'a> {
    Display(&'a FormatOptions),
    Mathematica,
}

struct TextWriter<'a> {
    output: String,
    style: Style<'a>,
}

fn render(expression: &Expr, style: Style<'_>) -> String {
    let mut writer = TextWriter {
        output: String::new(),
        style,
    };
    writer.write_expr(expression, 0);
    writer.output
}

impl TextWriter<'_> {
    fn write_expr(&mut self, expr: &Expr, parent_precedence: u8) {
        if matches!(self.style, Style::Mathematica) && self.write_guarded_value(expr) {
            return;
        }
        let view = expr.view();
        let parens = precedence(view) < parent_precedence;
        if parens {
            self.output.push('(');
        }
        self.write_value(expr);
        if parens {
            self.output.push(')');
        }
    }

    fn write_guarded_value(&mut self, expr: &Expr) -> bool {
        let (unrestricted, extra) = guard_spelling(expr);
        if !unrestricted && extra.is_empty() {
            return false;
        }
        if !extra.is_empty() {
            self.start_cas_call(GUARD);
        }
        if unrestricted {
            self.start_cas_call(UNRESTRICTED);
        }
        self.write_value(expr);
        if unrestricted {
            self.output.push(']');
        }
        if !extra.is_empty() {
            self.output.push_str(", {");
            for (i, condition) in extra.into_iter().enumerate() {
                if i > 0 {
                    self.output.push_str(", ");
                }
                self.write_condition(condition);
            }
            self.output.push_str("}]");
        }
        true
    }

    fn write_value(&mut self, expr: &Expr) {
        match expr.view() {
            ExprView::Rational(value) => self.write_rational(value),
            ExprView::Symbol(symbol) => self.write_symbol(symbol.name()),
            ExprView::Add(terms) => {
                for (i, term) in terms.iter().enumerate() {
                    self.write_term(expr, term, i == 0);
                }
            }
            ExprView::Mul(factors) => {
                let (coefficient, rest) = split_product(factors);
                self.write_term_sign(coefficient.is_some_and(Signed::is_negative), true);
                self.write_product(expr, coefficient, rest);
            }
            ExprView::Pow { base, exponent } => self.write_power(base, exponent),
            ExprView::RationalPow { base, exponent } => {
                if matches!(self.style, Style::Mathematica)
                    && !base.as_rational().is_some_and(Signed::is_positive)
                {
                    self.start_cas_call(REAL_RATIONAL_POWER);
                    self.write_expr(base, 0);
                    self.output.push_str(", ");
                    self.write_rational(exponent);
                    self.output.push(']');
                } else {
                    self.write_expr(base, 4);
                    self.output.push_str("^(");
                    self.write_rational(exponent);
                    self.output.push(')');
                }
            }
            ExprView::Function { function, args } => self.write_call(function.name(), args),
        }
    }

    fn write_term(&mut self, parent: &Expr, term: &Expr, first: bool) {
        if matches!(self.style, Style::Mathematica) && unrestricted_operand(parent, term) {
            self.write_term_sign(false, first);
            self.write_operand(parent, term, 1);
            return;
        }
        match term.view() {
            ExprView::Rational(value) => {
                self.write_term_sign(value.is_negative(), first);
                self.write_rational(&value.abs());
            }
            ExprView::Mul(factors) => {
                let (coefficient, rest) = split_product(factors);
                self.write_term_sign(coefficient.is_some_and(Signed::is_negative), first);
                self.write_product(term, coefficient, rest);
            }
            _ => {
                self.write_term_sign(false, first);
                self.write_expr(term, 1);
            }
        }
    }

    fn write_term_sign(&mut self, negative: bool, first: bool) {
        self.output.push_str(match (negative, first) {
            (false, true) => "",
            (true, true) => "-",
            (false, false) => " + ",
            (true, false) => " - ",
        });
    }

    fn write_product(
        &mut self,
        parent: &Expr,
        coefficient: Option<&BigRational>,
        factors: &[Expr],
    ) {
        let mut wrote_factor = false;
        if let Some(coefficient) = coefficient {
            let magnitude = coefficient.abs();
            if !magnitude.is_one() {
                self.write_rational(&magnitude);
                wrote_factor = true;
            }
        }
        let join = match self.style {
            Style::Display(options) => options.multiplication_operator.as_str(),
            Style::Mathematica => "*",
        };
        let mathematica = matches!(self.style, Style::Mathematica);
        let suffix_is_grouped = |factor: &&Expr| mathematica && grouped_base(factor.view());
        for factor in factors
            .iter()
            .filter(|factor| !suffix_is_grouped(factor))
            .chain(factors.iter().filter(suffix_is_grouped))
        {
            if wrote_factor {
                self.output.push_str(join);
            }
            self.write_operand(parent, factor, 2);
            wrote_factor = true;
        }
    }

    fn write_operand(&mut self, parent: &Expr, operand: &Expr, precedence: u8) {
        if matches!(self.style, Style::Mathematica) && unrestricted_operand(parent, operand) {
            self.start_cas_call(UNRESTRICTED);
            self.write_value(operand);
            self.output.push(']');
        } else {
            self.write_expr(operand, precedence);
        }
    }

    fn write_power(&mut self, base: &Expr, exponent: &BigInt) {
        self.write_expr(base, 4);
        if let Style::Display(options) = self.style
            && options.num_exp_as_superscript
            && let Some(small) = exponent.to_i8().filter(|e| (-99..=99).contains(e))
        {
            if small.is_negative() {
                self.output.push('⁻');
            }
            for digit in small.unsigned_abs().to_string().bytes() {
                self.output
                    .push(SUPERSCRIPT_DIGITS[usize::from(digit - b'0')]);
            }
        } else {
            self.output.push('^');
            self.write_integer(exponent);
        }
    }

    fn write_call(&mut self, name: &str, args: &[Expr]) {
        match self.style {
            Style::Display(options) => {
                self.output.push_str(display_name(name, options));
                self.output.push('(');
                self.write_args(args);
                self.output.push(')');
            }
            Style::Mathematica if args.is_empty() && ExactConstant::from_name(name).is_some() => {
                self.output.push_str(name);
            }
            Style::Mathematica => {
                if let ("Power", [base, exponent]) = (name, args)
                    && exponent.as_rational().is_none()
                {
                    self.write_expr(base, 4);
                    self.output.push('^');
                    self.write_expr(exponent, 3);
                    return;
                }
                if let ("Power", [base, exponent]) = (name, args)
                    && base.as_rational().is_none()
                    && exponent
                        .as_rational()
                        .is_some_and(|value| !value.is_integer())
                {
                    self.output.push_str("Power[");
                    self.write_args(args);
                    self.output.push(']');
                    return;
                }
                if let (DERIVATIVE_FUNCTION_NAME, [order, function, argument]) = (name, args)
                    && function.as_symbol().is_some()
                    && !order.as_rational().is_some_and(Zero::is_zero)
                {
                    self.output.push_str("Derivative[");
                    self.write_expr(order, 0);
                    self.output.push_str("][");
                    self.write_expr(function, 0);
                    self.output.push_str("][");
                    self.write_expr(argument, 0);
                    self.output.push(']');
                    return;
                }
                if let Some(head) = print_head(name, args.len()) {
                    self.output.push_str(&head);
                    self.output.push('[');
                } else {
                    self.start_cas_call(APPLY);
                    self.write_string(name);
                    if !args.is_empty() {
                        self.output.push_str(", ");
                    }
                }
                self.write_args(args);
                self.output.push(']');
            }
        }
    }

    fn write_args(&mut self, args: &[Expr]) {
        for (i, arg) in args.iter().enumerate() {
            if i > 0 {
                self.output.push_str(", ");
            }
            self.write_expr(arg, 0);
        }
    }

    fn write_symbol(&mut self, name: &str) {
        match self.style {
            Style::Display(options) => self.output.push_str(display_name(name, options)),
            Style::Mathematica => {
                if ExactConstant::from_name(name).is_none()
                    && let Some(name) = print_name(name)
                {
                    self.output.push_str(&name);
                } else {
                    self.start_cas_call(SYMBOL);
                    self.write_string(name);
                    self.output.push(']');
                }
            }
        }
    }

    fn write_rational(&mut self, value: &BigRational) {
        self.write_integer(value.numer());
        if !value.denom().is_one() {
            self.output.push('/');
            self.write_integer(value.denom());
        }
    }

    fn write_integer(&mut self, value: &BigInt) {
        let text = value.to_string();
        let Style::Display(FormatOptions {
            number_thousands_separator: Some(separator),
            ..
        }) = self.style
        else {
            self.output.push_str(&text);
            return;
        };
        let digits = if let Some(digits) = text.strip_prefix('-') {
            self.output.push('-');
            digits
        } else {
            text.as_str()
        };
        for (i, digit) in digits.bytes().enumerate() {
            if i > 0 && (digits.len() - i).is_multiple_of(3) {
                self.output.push(*separator);
            }
            self.output.push(char::from(digit));
        }
    }

    fn write_condition(&mut self, condition: &DomainCondition) {
        match condition {
            DomainCondition::NonZero(expr) => {
                self.start_cas_call(NONZERO);
                self.write_expr(expr, 0);
                self.output.push(']');
            }
            DomainCondition::Predicate { name, args } => {
                self.start_cas_call(PREDICATE);
                self.write_string(name);
                self.output.push_str(", {");
                self.write_args(args);
                self.output.push_str("}]");
            }
        }
    }

    fn start_cas_call(&mut self, name: &str) {
        self.output.push_str(&name.replace("::", "`"));
        self.output.push('[');
    }

    fn write_string(&mut self, value: &str) {
        use std::fmt::Write as _;

        self.output.push('"');
        for ch in value.chars() {
            match ch {
                '"' => self.output.push_str("\\\""),
                '\\' => self.output.push_str("\\\\"),
                '\n' => self.output.push_str("\\n"),
                '\r' => self.output.push_str("\\r"),
                '\t' => self.output.push_str("\\t"),
                ch if ch.is_control() => write!(self.output, "\\:{:04x}", ch as u32).unwrap(),
                ch => self.output.push(ch),
            }
        }
        self.output.push('"');
    }
}

fn split_product(factors: &[Expr]) -> (Option<&BigRational>, &[Expr]) {
    match factors.split_first() {
        Some((head, rest)) if head.as_rational().is_some() => (head.as_rational(), rest),
        _ => (None, factors),
    }
}

fn grouped_base(view: ExprView<'_>) -> bool {
    match view {
        ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
            precedence(base.view()) < 4
        }
        _ => precedence(view) < 2,
    }
}

fn display_name<'a>(name: &'a str, options: &FormatOptions) -> &'a str {
    if options.show_namespaces {
        name
    } else {
        name.rsplit("::")
            .next()
            .expect("split always has a component")
    }
}

fn guard_spelling(expr: &Expr) -> (bool, Vec<&DomainCondition>) {
    let inherent = match expr.view() {
        ExprView::Pow { base, exponent } if exponent.is_negative() => {
            Expr::pow(base.clone(), exponent.clone()).ok()
        }
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(base.clone(), exponent.clone()).ok()
        }
        ExprView::Function { function, args }
            if matches!(function.name(), "ArcTanh" | "ArcCoth") =>
        {
            Some(Expr::apply(function.name(), args.iter().cloned()))
        }
        _ => None,
    };
    let actual = expr.domain_conditions();
    let intrinsic = inherent
        .as_ref()
        .map_or(&[] as &[DomainCondition], Expr::domain_conditions);
    let unrestricted = intrinsic
        .iter()
        .any(|condition| !actual.contains(condition));
    let additional = actual
        .iter()
        .filter(|condition| {
            unrestricted
                || (!intrinsic.contains(condition)
                    && !expr.children().iter().any(|child| {
                        !unrestricted_operand(expr, child)
                            && child.domain_conditions().contains(condition)
                    }))
        })
        .collect();
    (unrestricted, additional)
}

fn unrestricted_operand(parent: &Expr, operand: &Expr) -> bool {
    // Commutative normalization can add a restriction to a rebuilt operand
    // without treating it as an input restriction of the parent.
    matches!(parent.view(), ExprView::Add(_) | ExprView::Mul(_))
        && operand
            .domain_conditions()
            .iter()
            .any(|condition| !parent.domain_conditions().contains(condition))
}

fn precedence(view: ExprView<'_>) -> u8 {
    match view {
        ExprView::Add(_) => 1,
        ExprView::Mul(_) => 2,
        ExprView::Rational(value) if value.is_negative() || !value.is_integer() => 2,
        ExprView::Pow { .. } | ExprView::RationalPow { .. } => 3,
        ExprView::Function { function, args }
            if function.name() == "Power"
                && matches!(args, [_, exponent] if exponent.as_rational().is_none()) =>
        {
            3
        }
        _ => 4,
    }
}

const SUPERSCRIPT_DIGITS: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
